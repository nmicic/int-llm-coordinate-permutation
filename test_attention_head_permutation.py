#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from experiments.attention_head_permutation import attention_permutation as ap
import token_permutation as tp


ROOT = Path(__file__).resolve().parent


class AttentionHeadPermutationTests(unittest.TestCase):
    @staticmethod
    def write_gqa_fixture(
        path: Path,
        *,
        num_heads: int = 8,
        num_kv_heads: int = 2,
        head_dim: int = 2,
        vocab_size: int = 11,
        num_layers: int = 2,
        lm_head_tied: bool = False,
    ) -> None:
        hidden_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        intermediate_dim = 3 * hidden_dim
        tensors: list[tuple[str, int, int]] = [
            ("model.embed_tokens.weight", vocab_size, hidden_dim),
            ("model.norm.weight", hidden_dim, 0),
        ]
        if not lm_head_tied:
            tensors.append(("lm_head.weight", vocab_size, hidden_dim))
        for layer in range(num_layers):
            prefix = f"model.layers.{layer}"
            tensors.extend(
                [
                    (f"{prefix}.input_layernorm.weight", hidden_dim, 0),
                    (
                        f"{prefix}.self_attn.q_proj.weight",
                        hidden_dim,
                        hidden_dim,
                    ),
                    (
                        f"{prefix}.self_attn.k_proj.weight",
                        kv_dim,
                        hidden_dim,
                    ),
                    (
                        f"{prefix}.self_attn.v_proj.weight",
                        kv_dim,
                        hidden_dim,
                    ),
                    (
                        f"{prefix}.self_attn.o_proj.weight",
                        hidden_dim,
                        hidden_dim,
                    ),
                    (f"{prefix}.post_attention_layernorm.weight", hidden_dim, 0),
                    (
                        f"{prefix}.mlp.gate_proj.weight",
                        intermediate_dim,
                        hidden_dim,
                    ),
                    (
                        f"{prefix}.mlp.up_proj.weight",
                        intermediate_dim,
                        hidden_dim,
                    ),
                    (
                        f"{prefix}.mlp.down_proj.weight",
                        hidden_dim,
                        intermediate_dim,
                    ),
                ]
            )

        index_offset = tp.MGW_HEADER.size + tp.MGW_CONFIG.size
        data_offset = index_offset + len(tensors) * tp.MGW_INDEX.size
        data_offset = (data_offset + 7) & ~7
        offsets: list[int] = []
        cursor = data_offset
        for _name, shape0, shape1 in tensors:
            elements = shape0 if shape1 == 0 else shape0 * shape1
            offsets.append(cursor)
            cursor += elements * 8

        config = [0] * 16
        config[0] = hidden_dim
        config[1] = num_heads
        config[2] = num_kv_heads
        config[3] = head_dim
        config[4] = num_layers
        config[5] = intermediate_dim
        config[6] = vocab_size
        config[7] = 16
        config[8] = 10_000
        config[9] = int(lm_head_tied)

        with path.open("wb") as file_obj:
            file_obj.write(
                tp.MGW_HEADER.pack(
                    tp.MGW_MAGIC,
                    tp.MGW_VERSION,
                    tp.MGW_ENDIAN_TAG,
                    len(tensors),
                    index_offset,
                    data_offset,
                    bytes(32),
                )
            )
            file_obj.write(tp.MGW_CONFIG.pack(*config))
            for (name, shape0, shape1), offset in zip(tensors, offsets):
                ndims = 1 if shape1 == 0 else 2
                elements = shape0 if ndims == 1 else shape0 * shape1
                file_obj.write(
                    tp.MGW_INDEX.pack(
                        name.encode("ascii").ljust(64, b"\0"),
                        elements,
                        offset,
                        ndims,
                        shape0,
                        shape1,
                        0,
                    )
                )
            file_obj.write(bytes(data_offset - file_obj.tell()))
            for tensor_index, (_name, shape0, shape1) in enumerate(tensors):
                elements = shape0 if shape1 == 0 else shape0 * shape1
                values = [
                    (
                        (tensor_index + 7) * (element + 11)
                        + 3 * element * element
                    )
                    % 37
                    - 18
                    for element in range(elements)
                ]
                file_obj.write(struct.pack(f"<{elements}q", *values))

    @staticmethod
    def read_matrix(path: Path, name: str) -> list[list[int]]:
        info = tp.parse_mgw(path)
        tensor = next(tensor for tensor in info.tensors if tensor.name == name)
        with path.open("rb") as file_obj:
            file_obj.seek(tensor.data_offset)
            raw = file_obj.read(tensor.byte_size)
        values = struct.unpack(f"<{tensor.num_elements}q", raw)
        return [
            list(values[row * tensor.shape1 : (row + 1) * tensor.shape1])
            for row in range(tensor.shape0)
        ]

    @staticmethod
    def matvec(matrix: list[list[int]], value: list[int]) -> list[int]:
        return [sum(a * b for a, b in zip(row, value)) for row in matrix]

    @staticmethod
    def position_mix(head: list[int], position: int) -> list[int]:
        """A deterministic per-head 2-D analogue of a rotary operation."""
        if len(head) != 2:
            raise AssertionError("fixture expects head_dim=2")
        a, b = head
        return [
            (position + 1) * a - position * b,
            position * a + (position + 1) * b,
        ]

    @classmethod
    def gqa_fixture_forward(
        cls,
        path: Path,
        sequence: list[list[int]],
    ) -> list[list[int]]:
        info = tp.parse_mgw(path)
        config = ap.read_attention_config(path)
        plans = ap.discover_attention_plans(info, config)
        hidden = [value[:] for value in sequence]
        group = config.gqa_group
        hd = config.head_dim

        for plan in plans:
            q_matrix = cls.read_matrix(path, plan.q_tensor.name)
            k_matrix = cls.read_matrix(path, plan.k_tensor.name)
            v_matrix = cls.read_matrix(path, plan.v_tensor.name)
            o_matrix = cls.read_matrix(path, plan.o_tensor.name)

            q_sequence = [cls.matvec(q_matrix, value) for value in hidden]
            k_sequence = [cls.matvec(k_matrix, value) for value in hidden]
            v_sequence = [cls.matvec(v_matrix, value) for value in hidden]
            for position in range(len(hidden)):
                for head in range(config.num_heads):
                    begin = head * hd
                    q_sequence[position][begin : begin + hd] = cls.position_mix(
                        q_sequence[position][begin : begin + hd], position
                    )
                for head in range(config.num_kv_heads):
                    begin = head * hd
                    k_sequence[position][begin : begin + hd] = cls.position_mix(
                        k_sequence[position][begin : begin + hd], position
                    )

            layer_output: list[list[int]] = []
            for position in range(len(hidden)):
                attention = [0] * config.hidden_dim
                for q_head in range(config.num_heads):
                    kv_head = q_head // group
                    q_begin = q_head * hd
                    kv_begin = kv_head * hd
                    q_value = q_sequence[position][q_begin : q_begin + hd]
                    for source_position in range(position + 1):
                        k_value = k_sequence[source_position][
                            kv_begin : kv_begin + hd
                        ]
                        v_value = v_sequence[source_position][
                            kv_begin : kv_begin + hd
                        ]
                        score = sum(a * b for a, b in zip(q_value, k_value))
                        for coordinate in range(hd):
                            attention[q_begin + coordinate] += (
                                score * v_value[coordinate]
                            )
                projected = cls.matvec(o_matrix, attention)
                layer_output.append(
                    [a + b for a, b in zip(hidden[position], projected)]
                )
            hidden = layer_output
        return hidden

    def test_committed_microgpt_checkpoint_is_exact(self) -> None:
        compiler = shutil.which(os.environ.get("CC", "cc"))
        if compiler is None:
            self.skipTest("C compiler is unavailable")

        source = ROOT / "source" / "model.mgw"
        config = ap.read_attention_config(source)
        plans = ap.discover_attention_plans(tp.parse_mgw(source), config)
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].family, "microgpt")
        self.assertEqual(config.num_heads, 4)
        self.assertEqual(config.num_kv_heads, 4)
        self.assertEqual(config.head_dim, 8)
        self.assertEqual(
            sum(tensor.byte_size for tensor in plans[0].tensors),
            32_768,
        )

        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            key = temp / "test-key.bin"
            key.write_bytes(b"committed MicroGPT attention test key v1")
            permuted = temp / "permuted.mgw"
            restored = temp / "restored.mgw"
            ap.convert_attention(source, permuted, key)
            ap.verify_attention(source, permuted, key)
            ap.convert_attention(permuted, restored, key, inverse=True)
            self.assertEqual(source.read_bytes(), restored.read_bytes())

            executable = temp / "microgpt_logit_hash"
            subprocess.run(
                [
                    compiler,
                    "-O2",
                    "-fwrapv",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wno-unused-function",
                    "-Wno-unused-variable",
                    "-std=c11",
                    "-I",
                    str(ROOT / "source"),
                    "-DFP_MATH_WITH_STDIO",
                    "-DFP_MATH_INT128_ALIASES",
                    str(
                        ROOT
                        / "experiments"
                        / "mlp_neuron_permutation"
                        / "microgpt_logit_hash.c"
                    ),
                    "-o",
                    str(executable),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            baseline = subprocess.run(
                [str(executable), str(source)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            transformed = subprocess.run(
                [str(executable), str(permuted)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            self.assertEqual(baseline, transformed)
            self.assertIn("forwards=216 logits=5832", baseline)
            self.assertIn("logits_fnv64=1a0d733eab674a86", baseline)

    def test_llama_gqa_fixture_is_exact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            source = temp / "source.mgw"
            permuted = temp / "permuted.mgw"
            restored = temp / "restored.mgw"
            tampered = temp / "tampered.mgw"
            key = temp / "test-key.bin"
            # This fixed vector swaps both KV groups in both fixture layers,
            # while also exercising independent Q-head order inside each group.
            key.write_bytes(
                b"Llama grouped-query attention fixture key v1 candidate 1"
            )
            self.write_gqa_fixture(source)

            config = ap.read_attention_config(source)
            plans = ap.discover_attention_plans(tp.parse_mgw(source), config)
            self.assertEqual(len(plans), 2)
            self.assertEqual(config.num_heads, 8)
            self.assertEqual(config.num_kv_heads, 2)
            self.assertEqual(config.gqa_group, 4)
            for plan in plans:
                maps = ap.derive_head_maps(key.read_bytes(), plan)
                self.assertEqual(
                    sorted(maps.q_old_to_new), list(range(config.num_heads))
                )
                self.assertEqual(
                    sorted(maps.kv_old_to_new),
                    list(range(config.num_kv_heads)),
                )
                self.assertEqual(maps.kv_old_to_new, (1, 0))
                for old_q, new_q in enumerate(maps.q_old_to_new):
                    self.assertEqual(
                        maps.kv_old_to_new[old_q // config.gqa_group],
                        new_q // config.gqa_group,
                    )

            original_numpy = ap.np
            ap.np = None
            try:
                ap.convert_attention(source, permuted, key)
                ap.verify_attention(source, permuted, key)
                ap.convert_attention(permuted, restored, key, inverse=True)
            finally:
                ap.np = original_numpy
            self.assertEqual(source.read_bytes(), restored.read_bytes())

            hidden_dim = config.hidden_dim
            for sequence in (
                [
                    [((position + 2) * (index + 3)) % 11 - 5 for index in range(hidden_dim)]
                    for position in range(3)
                ],
                [
                    [((position + 5) * (index * index + 1)) % 17 - 8 for index in range(hidden_dim)]
                    for position in range(4)
                ],
            ):
                self.assertEqual(
                    self.gqa_fixture_forward(source, sequence),
                    self.gqa_fixture_forward(permuted, sequence),
                )

            shutil.copyfile(permuted, tampered)
            info = tp.parse_mgw(source)
            unrelated = next(
                tensor
                for tensor in info.tensors
                if tensor.name == "model.layers.0.input_layernorm.weight"
            )
            with tampered.open("r+b") as file_obj:
                file_obj.seek(unrelated.data_offset)
                original = file_obj.read(1)
                file_obj.seek(unrelated.data_offset)
                file_obj.write(bytes([original[0] ^ 1]))
            with self.assertRaisesRegex(
                tp.SpikeError, "outside transformed attention tensors"
            ):
                ap.verify_attention(source, tampered, key)

    def test_single_kv_head_is_supported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            source = temp / "source.mgw"
            key = b"single KV head fixture key v1"
            self.write_gqa_fixture(
                source,
                num_heads=4,
                num_kv_heads=1,
                head_dim=2,
                num_layers=1,
            )
            config = ap.read_attention_config(source)
            plan = ap.discover_attention_plans(
                tp.parse_mgw(source), config
            )[0]
            maps = ap.derive_head_maps(key, plan)
            self.assertEqual(maps.kv_old_to_new, (0,))
            self.assertEqual(sorted(maps.q_old_to_new), [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
