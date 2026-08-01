#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

import json
import math
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

from experiments.safetensors_coordinate_permutation import (
    all_axis_safetensors as sas,
)
import safetensors_permutation as st
import token_permutation as tp


class SafeTensorsCoordinatePermutationTests(unittest.TestCase):
    HIDDEN = 8
    INTERMEDIATE = 12
    HEADS = 4
    KV_HEADS = 2
    HEAD_DIM = 2
    LAYERS = 2
    VOCAB = 11

    @classmethod
    def tensor_specs(cls, tied: bool = False):
        specs: list[tuple[str, tuple[int, ...]]] = [
            ("model.embed_tokens.weight", (cls.VOCAB, cls.HIDDEN)),
            ("model.norm.weight", (cls.HIDDEN,)),
        ]
        if not tied:
            specs.append(("lm_head.weight", (cls.VOCAB, cls.HIDDEN)))
        kv_dim = cls.KV_HEADS * cls.HEAD_DIM
        for layer in range(cls.LAYERS):
            prefix = f"model.layers.{layer}"
            specs.extend(
                (
                    (f"{prefix}.input_layernorm.weight", (cls.HIDDEN,)),
                    (
                        f"{prefix}.self_attn.q_proj.weight",
                        (cls.HIDDEN, cls.HIDDEN),
                    ),
                    (
                        f"{prefix}.self_attn.k_proj.weight",
                        (kv_dim, cls.HIDDEN),
                    ),
                    (
                        f"{prefix}.self_attn.v_proj.weight",
                        (kv_dim, cls.HIDDEN),
                    ),
                    (
                        f"{prefix}.self_attn.o_proj.weight",
                        (cls.HIDDEN, cls.HIDDEN),
                    ),
                    (f"{prefix}.post_attention_layernorm.weight", (cls.HIDDEN,)),
                    (
                        f"{prefix}.mlp.gate_proj.weight",
                        (cls.INTERMEDIATE, cls.HIDDEN),
                    ),
                    (
                        f"{prefix}.mlp.up_proj.weight",
                        (cls.INTERMEDIATE, cls.HIDDEN),
                    ),
                    (
                        f"{prefix}.mlp.down_proj.weight",
                        (cls.HIDDEN, cls.INTERMEDIATE),
                    ),
                )
            )
        return specs

    @classmethod
    def config(cls, tied: bool = False) -> dict[str, object]:
        return {
            "architectures": ["LlamaForCausalLM"],
            "hidden_act": "silu",
            "hidden_size": cls.HIDDEN,
            "intermediate_size": cls.INTERMEDIATE,
            "model_type": "llama",
            "num_attention_heads": cls.HEADS,
            "num_hidden_layers": cls.LAYERS,
            "num_key_value_heads": cls.KV_HEADS,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "tie_word_embeddings": tied,
            "vocab_size": cls.VOCAB,
        }

    @staticmethod
    def _elements(shape: tuple[int, ...]) -> int:
        result = 1
        for dimension in shape:
            result *= dimension
        return result

    @classmethod
    def _float_values(cls, name: str, shape: tuple[int, ...], seed: int):
        count = cls._elements(shape)
        if name.endswith("layernorm.weight") or name == "model.norm.weight":
            return [0.96 + 0.01 * ((index + seed) % 7) for index in range(count)]
        if name == "model.embed_tokens.weight":
            return [
                0.035 * (((index * 5 + seed * 3) % 17) - 8)
                for index in range(count)
            ]
        if name == "lm_head.weight":
            return [
                0.027 * (((index * 7 + seed * 5) % 19) - 9)
                for index in range(count)
            ]
        return [
            0.018 * (((index * 11 + seed * 7) % 23) - 11)
            for index in range(count)
        ]

    @classmethod
    def write_fixture(
        cls,
        model_path: Path,
        config_path: Path,
        *,
        mixed_dtypes: bool,
        tied: bool = False,
    ) -> None:
        payloads: list[tuple[str, str, tuple[int, ...], bytes]] = []
        dtype_cycle = ("BF16", "F16", "F32")
        for tensor_index, (name, shape) in enumerate(cls.tensor_specs(tied)):
            count = cls._elements(shape)
            dtype = dtype_cycle[tensor_index % len(dtype_cycle)] if mixed_dtypes else "F32"
            if dtype == "F32":
                values = cls._float_values(name, shape, tensor_index + 1)
                payload = struct.pack(f"<{count}f", *values)
            else:
                raw_values = [
                    (tensor_index * 4099 + index * 131 + 17) & 0xFFFF
                    for index in range(count)
                ]
                payload = struct.pack(f"<{count}H", *raw_values)
            payloads.append((name, dtype, shape, payload))

        header: dict[str, object] = {
            "__metadata__": {"fixture": "all-axis-fp"}
        }
        cursor = 0
        for name, dtype, shape, payload in payloads:
            header[name] = {
                "dtype": dtype,
                "shape": list(shape),
                "data_offsets": [cursor, cursor + len(payload)],
            }
            cursor += len(payload)
        encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
        # Always retain valid JSON padding so a non-weight tamper can stay parseable.
        encoded += b" " * (8 - len(encoded) % 8)
        with model_path.open("wb") as file_obj:
            file_obj.write(st.SAFETENSORS_LENGTH.pack(len(encoded)))
            file_obj.write(encoded)
            for _name, _dtype, _shape, payload in payloads:
                file_obj.write(payload)
        config_path.write_text(json.dumps(cls.config(tied)), encoding="utf-8")

    @staticmethod
    def write_controls(root: Path):
        map_path = root / "token.tpmap"
        mlp_key = root / "mlp-key.bin"
        attention_key = root / "attention-key.bin"
        hidden_key = root / "hidden-key.bin"
        token_map = tp.generate_map(
            SafeTensorsCoordinatePermutationTests.VOCAB,
            b"SafeTensors all-axis vocabulary fixture key v1",
        )
        tp.write_map(map_path, token_map)
        mlp_key.write_bytes(b"SafeTensors all-axis MLP fixture key v1")
        attention_key.write_bytes(
            b"SafeTensors all-axis attention fixture key v1"
        )
        hidden_key.write_bytes(b"SafeTensors all-axis hidden fixture key v1")
        return map_path, mlp_key, attention_key, hidden_key, token_map

    @staticmethod
    def read_tensor(path: Path, name: str):
        info = st.parse_safetensors(path)
        tensor = next(tensor for tensor in info.tensors if tensor.name == name)
        if tensor.dtype != "F32":
            raise AssertionError("functional fixture requires F32")
        with path.open("rb") as file_obj:
            file_obj.seek(tensor.data_offset)
            raw = file_obj.read(tensor.byte_size)
        values = list(struct.unpack(f"<{tensor.num_elements}f", raw))
        if tensor.ndims == 1:
            return values
        return [
            values[row * tensor.shape1 : (row + 1) * tensor.shape1]
            for row in range(tensor.shape0)
        ]

    @staticmethod
    def matvec(matrix, value):
        return [sum(weight * item for weight, item in zip(row, value)) for row in matrix]

    @staticmethod
    def rms_norm(value, weights):
        scale = 1.0 / math.sqrt(
            sum(item * item for item in value) / len(value) + 1e-5
        )
        return [item * scale * weight for item, weight in zip(value, weights)]

    @staticmethod
    def rotate(head, position: int):
        cosine = math.cos(float(position))
        sine = math.sin(float(position))
        return [
            head[0] * cosine - head[1] * sine,
            head[0] * sine + head[1] * cosine,
        ]

    @classmethod
    def forward(cls, path: Path, tokens: list[int]):
        hidden = [
            cls.read_tensor(path, "model.embed_tokens.weight")[token][:]
            for token in tokens
        ]
        group = cls.HEADS // cls.KV_HEADS
        for layer in range(cls.LAYERS):
            prefix = f"model.layers.{layer}"
            input_norm = cls.read_tensor(
                path, f"{prefix}.input_layernorm.weight"
            )
            normed = [cls.rms_norm(value, input_norm) for value in hidden]
            q_matrix = cls.read_tensor(
                path, f"{prefix}.self_attn.q_proj.weight"
            )
            k_matrix = cls.read_tensor(
                path, f"{prefix}.self_attn.k_proj.weight"
            )
            v_matrix = cls.read_tensor(
                path, f"{prefix}.self_attn.v_proj.weight"
            )
            o_matrix = cls.read_tensor(
                path, f"{prefix}.self_attn.o_proj.weight"
            )
            q_sequence = [cls.matvec(q_matrix, value) for value in normed]
            k_sequence = [cls.matvec(k_matrix, value) for value in normed]
            v_sequence = [cls.matvec(v_matrix, value) for value in normed]
            for position in range(len(hidden)):
                for head in range(cls.HEADS):
                    begin = head * cls.HEAD_DIM
                    q_sequence[position][begin : begin + cls.HEAD_DIM] = cls.rotate(
                        q_sequence[position][begin : begin + cls.HEAD_DIM],
                        position,
                    )
                for head in range(cls.KV_HEADS):
                    begin = head * cls.HEAD_DIM
                    k_sequence[position][begin : begin + cls.HEAD_DIM] = cls.rotate(
                        k_sequence[position][begin : begin + cls.HEAD_DIM],
                        position,
                    )

            after_attention = []
            for position in range(len(hidden)):
                attention = [0.0] * cls.HIDDEN
                for q_head in range(cls.HEADS):
                    kv_head = q_head // group
                    q_begin = q_head * cls.HEAD_DIM
                    kv_begin = kv_head * cls.HEAD_DIM
                    q_value = q_sequence[position][
                        q_begin : q_begin + cls.HEAD_DIM
                    ]
                    scores = []
                    for source_position in range(position + 1):
                        k_value = k_sequence[source_position][
                            kv_begin : kv_begin + cls.HEAD_DIM
                        ]
                        scores.append(
                            sum(a * b for a, b in zip(q_value, k_value))
                            / math.sqrt(cls.HEAD_DIM)
                        )
                    maximum = max(scores)
                    exponentials = [math.exp(score - maximum) for score in scores]
                    denominator = sum(exponentials)
                    for source_position, exponential in enumerate(exponentials):
                        coefficient = exponential / denominator
                        v_value = v_sequence[source_position][
                            kv_begin : kv_begin + cls.HEAD_DIM
                        ]
                        for coordinate in range(cls.HEAD_DIM):
                            attention[q_begin + coordinate] += (
                                coefficient * v_value[coordinate]
                            )
                projected = cls.matvec(o_matrix, attention)
                after_attention.append(
                    [a + b for a, b in zip(hidden[position], projected)]
                )

            post_norm = cls.read_tensor(
                path, f"{prefix}.post_attention_layernorm.weight"
            )
            gate_matrix = cls.read_tensor(
                path, f"{prefix}.mlp.gate_proj.weight"
            )
            up_matrix = cls.read_tensor(
                path, f"{prefix}.mlp.up_proj.weight"
            )
            down_matrix = cls.read_tensor(
                path, f"{prefix}.mlp.down_proj.weight"
            )
            next_hidden = []
            for residual in after_attention:
                value = cls.rms_norm(residual, post_norm)
                gate = cls.matvec(gate_matrix, value)
                up = cls.matvec(up_matrix, value)
                intermediate = [
                    (gate_item / (1.0 + math.exp(-gate_item))) * up_item
                    for gate_item, up_item in zip(gate, up)
                ]
                projected = cls.matvec(down_matrix, intermediate)
                next_hidden.append(
                    [a + b for a, b in zip(residual, projected)]
                )
            hidden = next_hidden

        final_norm = cls.read_tensor(path, "model.norm.weight")
        head = cls.read_tensor(path, "lm_head.weight")
        return [
            cls.matvec(head, cls.rms_norm(value, final_norm))
            for value in hidden
        ]

    def test_mixed_dtype_conversion_inverse_fallback_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.safetensors"
            config = root / "config.json"
            permuted = root / "permuted.safetensors"
            restored = root / "restored.safetensors"
            tampered = root / "tampered.safetensors"
            self.write_fixture(source, config, mixed_dtypes=True)
            controls = self.write_controls(root)
            map_path, mlp_key, attention_key, hidden_key, _token_map = controls

            original_numpy = sas.np
            sas.np = None
            try:
                sas.convert_all_axes(
                    source,
                    permuted,
                    config,
                    map_path,
                    mlp_key,
                    attention_key,
                    hidden_key,
                )
                sas.verify_all_axes(
                    source,
                    permuted,
                    config,
                    map_path,
                    mlp_key,
                    attention_key,
                    hidden_key,
                )
                sas.convert_all_axes(
                    permuted,
                    restored,
                    config,
                    map_path,
                    mlp_key,
                    attention_key,
                    hidden_key,
                    inverse=True,
                )
            finally:
                sas.np = original_numpy
            self.assertEqual(source.read_bytes(), restored.read_bytes())
            self.assertEqual(
                {"BF16", "F16", "F32"},
                {tensor.dtype for tensor in st.parse_safetensors(source).tensors},
            )

            shutil.copyfile(permuted, tampered)
            info = st.parse_safetensors(tampered)
            with tampered.open("r+b") as file_obj:
                file_obj.seek(info.data_offset - 1)
                self.assertEqual(file_obj.read(1), b" ")
                file_obj.seek(info.data_offset - 1)
                file_obj.write(b"\n")
            with self.assertRaisesRegex(tp.SpikeError, "outside learned tensors"):
                sas.verify_all_axes(
                    source,
                    tampered,
                    config,
                    map_path,
                    mlp_key,
                    attention_key,
                    hidden_key,
                )

    def test_full_fp_graph_is_equivalent_with_boundary_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.safetensors"
            config = root / "config.json"
            permuted = root / "permuted.safetensors"
            self.write_fixture(source, config, mixed_dtypes=False)
            controls = self.write_controls(root)
            map_path, mlp_key, attention_key, hidden_key, token_map = controls
            sas.convert_all_axes(
                source,
                permuted,
                config,
                map_path,
                mlp_key,
                attention_key,
                hidden_key,
            )
            sas.verify_all_axes(
                source,
                permuted,
                config,
                map_path,
                mlp_key,
                attention_key,
                hidden_key,
            )

            for original_tokens in ([0, 2, 4], [7, 1, 9, 3]):
                expected = self.forward(source, list(original_tokens))
                physical_tokens = [
                    token_map.old_to_new[token] for token in original_tokens
                ]
                physical = self.forward(permuted, physical_tokens)
                restored = [
                    [
                        logits[token_map.old_to_new[old_id]]
                        for old_id in range(token_map.vocab_size)
                    ]
                    for logits in physical
                ]
                for expected_row, restored_row in zip(expected, restored):
                    for expected_value, restored_value in zip(
                        expected_row, restored_row
                    ):
                        self.assertTrue(
                            math.isclose(
                                expected_value,
                                restored_value,
                                rel_tol=1e-6,
                                abs_tol=1e-7,
                            ),
                            (expected_value, restored_value),
                        )

    def test_tied_output_head_is_classified(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "tied.safetensors"
            config_path = root / "config.json"
            self.write_fixture(
                source,
                config_path,
                mixed_dtypes=True,
                tied=True,
            )
            plan = sas.discover_plan(
                st.parse_safetensors(source),
                sas.load_llama_config(config_path),
            )
            self.assertNotIn("lm_head.weight", plan.by_name)
            self.assertEqual(
                len(self.tensor_specs(tied=True)), len(plan.tensors)
            )


if __name__ == "__main__":
    unittest.main()
