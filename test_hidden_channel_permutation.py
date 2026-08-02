#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from experiments.hidden_channel_permutation import hidden_permutation as hp
from experiments.hidden_channel_permutation import make_hidden_swap as hswap
import test_attention_head_permutation as attention_test
import token_permutation as tp


ROOT = Path(__file__).resolve().parent
WORD_BITS = 32
WORD_MASK = (1 << WORD_BITS) - 1
WORD_SIGN = 1 << (WORD_BITS - 1)


def wrap(value: int) -> int:
    value &= WORD_MASK
    return value - (1 << WORD_BITS) if value >= WORD_SIGN else value


class HiddenChannelPermutationTests(unittest.TestCase):
    @staticmethod
    def read_tensor_bytes(path: Path, tensor: tp.Tensor) -> bytes:
        with path.open("rb") as file_obj:
            file_obj.seek(tensor.data_offset)
            return file_obj.read(tensor.byte_size)

    @staticmethod
    def read_matrix(path: Path, name: str) -> list[list[int]]:
        return attention_test.AttentionHeadPermutationTests.read_matrix(path, name)

    @staticmethod
    def read_vector(path: Path, name: str) -> list[int]:
        info = tp.parse_mgw(path)
        tensor = next(tensor for tensor in info.tensors if tensor.name == name)
        if tensor.ndims != 1:
            raise AssertionError(f"{name} is not a vector")
        with path.open("rb") as file_obj:
            file_obj.seek(tensor.data_offset)
            raw = file_obj.read(tensor.byte_size)
        return list(struct.unpack(f"<{tensor.num_elements}q", raw))

    @staticmethod
    def matvec(matrix: list[list[int]], value: list[int]) -> list[int]:
        output: list[int] = []
        for row in matrix:
            accumulator = 0
            for weight, element in zip(row, value):
                accumulator = wrap(accumulator + wrap(weight * element))
            output.append(accumulator)
        return output

    @staticmethod
    def norm(value: list[int], weight: list[int]) -> list[int]:
        sum_squares = 0
        for element in value:
            sum_squares = wrap(sum_squares + wrap(element * element))
        scale = (sum_squares & 15) + 1
        return [wrap(element * factor * scale) for element, factor in zip(value, weight)]

    @staticmethod
    def position_mix(head: list[int], position: int) -> list[int]:
        if len(head) != 2:
            raise AssertionError("fixture expects head_dim=2")
        a, b = head
        return [
            wrap((position + 1) * a - position * b),
            wrap(position * a + (position + 1) * b),
        ]

    @classmethod
    def fixture_forward(cls, path: Path, tokens: list[int]) -> list[list[int]]:
        info = tp.parse_mgw(path)
        config = hp.matrix_io.read_attention_config(path)
        plan = hp.discover_hidden_plan(info)
        if plan.family != "llama":
            raise AssertionError("fixture must use Llama naming")
        group = config.gqa_group
        hd = config.head_dim

        embedding = cls.read_matrix(path, "model.embed_tokens.weight")
        hidden = [embedding[token][:] for token in tokens]
        for layer in range(config.num_layers):
            prefix = f"model.layers.{layer}"
            input_norm = cls.read_vector(
                path, f"{prefix}.input_layernorm.weight"
            )
            normed = [cls.norm(value, input_norm) for value in hidden]
            q_matrix = cls.read_matrix(
                path, f"{prefix}.self_attn.q_proj.weight"
            )
            k_matrix = cls.read_matrix(
                path, f"{prefix}.self_attn.k_proj.weight"
            )
            v_matrix = cls.read_matrix(
                path, f"{prefix}.self_attn.v_proj.weight"
            )
            o_matrix = cls.read_matrix(
                path, f"{prefix}.self_attn.o_proj.weight"
            )
            q_sequence = [cls.matvec(q_matrix, value) for value in normed]
            k_sequence = [cls.matvec(k_matrix, value) for value in normed]
            v_sequence = [cls.matvec(v_matrix, value) for value in normed]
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

            after_attention: list[list[int]] = []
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
                        score = 0
                        for q_item, k_item in zip(q_value, k_value):
                            score = wrap(score + wrap(q_item * k_item))
                        coefficient = wrap(score * score + 3 * score + 1)
                        for coordinate in range(hd):
                            destination = q_begin + coordinate
                            attention[destination] = wrap(
                                attention[destination]
                                + wrap(coefficient * v_value[coordinate])
                            )
                projected = cls.matvec(o_matrix, attention)
                after_attention.append(
                    [wrap(a + b) for a, b in zip(hidden[position], projected)]
                )

            post_norm = cls.read_vector(
                path, f"{prefix}.post_attention_layernorm.weight"
            )
            normed_mlp = [
                cls.norm(value, post_norm) for value in after_attention
            ]
            gate_matrix = cls.read_matrix(
                path, f"{prefix}.mlp.gate_proj.weight"
            )
            up_matrix = cls.read_matrix(
                path, f"{prefix}.mlp.up_proj.weight"
            )
            down_matrix = cls.read_matrix(
                path, f"{prefix}.mlp.down_proj.weight"
            )
            next_hidden: list[list[int]] = []
            for residual, value in zip(after_attention, normed_mlp):
                gate = cls.matvec(gate_matrix, value)
                up = cls.matvec(up_matrix, value)
                intermediate = [
                    wrap((gate_item if gate_item > 0 else 0) * up_item)
                    for gate_item, up_item in zip(gate, up)
                ]
                mlp_output = cls.matvec(down_matrix, intermediate)
                next_hidden.append(
                    [wrap(a + b) for a, b in zip(residual, mlp_output)]
                )
            hidden = next_hidden

        final_norm = cls.read_vector(path, "model.norm.weight")
        normalized = [cls.norm(value, final_norm) for value in hidden]
        head_name = (
            "model.embed_tokens.weight"
            if info.lm_head_tied
            else "lm_head.weight"
        )
        head = cls.read_matrix(path, head_name)
        return [cls.matvec(head, value) for value in normalized]

    def test_committed_microgpt_checkpoint_is_exact(self) -> None:
        compiler = shutil.which(os.environ.get("CC", "cc"))
        if compiler is None:
            self.skipTest("C compiler is unavailable")

        source = ROOT / "source" / "model.mgw"
        plan = hp.discover_hidden_plan(tp.parse_mgw(source))
        self.assertEqual(plan.family, "microgpt")
        self.assertEqual(plan.hidden_dim, 32)
        self.assertEqual(len(plan.tensors), 9)
        self.assertEqual(sum(t.byte_size for t in plan.tensors), 114_176)

        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            key = temp / "test-key.bin"
            key.write_bytes(b"committed MicroGPT residual basis test key v1")
            permuted = temp / "permuted.mgw"
            restored = temp / "restored.mgw"
            hp.convert_hidden(source, permuted, key)
            hp.verify_hidden(source, permuted, key)
            hp.convert_hidden(permuted, restored, key, inverse=True)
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
            self.assertIn("logits_fnv64=1a0d733eab674a86", baseline)

            order = temp / "hidden-swap-0-31.json"
            order_document = hswap.build_swap_document(source, 0, 31)
            order.write_text(
                json.dumps(order_document, indent=2) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(order_document["new_to_old"][0], 31)
            self.assertEqual(order_document["new_to_old"][31], 0)

            explicitly_swapped = temp / "explicitly-swapped.mgw"
            explicitly_restored = temp / "explicitly-restored.mgw"
            hp.convert_hidden(
                source,
                explicitly_swapped,
                permutation_path=order,
            )
            hp.verify_hidden(
                source,
                explicitly_swapped,
                permutation_path=order,
            )
            hp.convert_hidden(
                explicitly_swapped,
                explicitly_restored,
                permutation_path=order,
                inverse=True,
            )
            self.assertEqual(source.read_bytes(), explicitly_restored.read_bytes())
            expected_changed_positions = {
                "wte": 54,
                "wpe": 16,
                "lm_head": 54,
                "layers.0.attn_wq": 64,
                "layers.0.attn_wk": 64,
                "layers.0.attn_wv": 64,
                "layers.0.attn_wo": 64,
                "layers.0.mlp_fc1": 256,
                "layers.0.mlp_fc2": 256,
            }
            changed_positions: dict[str, int] = {}
            for tensor in plan.tensors:
                original_values = struct.unpack(
                    f"<{tensor.num_elements}q",
                    self.read_tensor_bytes(source, tensor),
                )
                swapped_values = struct.unpack(
                    f"<{tensor.num_elements}q",
                    self.read_tensor_bytes(explicitly_swapped, tensor),
                )
                changed_positions[tensor.name] = sum(
                    left != right
                    for left, right in zip(original_values, swapped_values)
                )
            self.assertEqual(changed_positions, expected_changed_positions)
            self.assertEqual(sum(changed_positions.values()), 892)

            explicitly_transformed = subprocess.run(
                [str(executable), str(explicitly_swapped)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            self.assertEqual(baseline, explicitly_transformed)

            random_order = temp / "hidden-random-64.json"
            random_document = hswap.build_random_swaps_document(
                source,
                64,
                "hidden-random-test-v1",
            )
            self.assertEqual(
                random_document["new_to_old"],
                [
                    27, 1, 4, 7, 25, 17, 10, 21,
                    5, 12, 24, 3, 11, 14, 31, 30,
                    23, 0, 6, 26, 9, 20, 16, 8,
                    2, 18, 29, 13, 28, 22, 15, 19,
                ],
            )
            self.assertEqual(
                random_document["metadata"]["moved_coordinates"],
                30,
            )
            self.assertEqual(
                random_document,
                hswap.build_random_swaps_document(
                    source,
                    64,
                    "hidden-random-test-v1",
                ),
            )
            random_order.write_text(
                json.dumps(random_document, indent=2) + "\n",
                encoding="utf-8",
            )
            randomly_permuted = temp / "randomly-permuted.mgw"
            randomly_restored = temp / "randomly-restored.mgw"
            hp.convert_hidden(
                source,
                randomly_permuted,
                permutation_path=random_order,
            )
            hp.verify_hidden(
                source,
                randomly_permuted,
                permutation_path=random_order,
            )
            hp.convert_hidden(
                randomly_permuted,
                randomly_restored,
                permutation_path=random_order,
                inverse=True,
            )
            self.assertEqual(source.read_bytes(), randomly_restored.read_bytes())
            random_transformed = subprocess.run(
                [str(executable), str(randomly_permuted)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            self.assertEqual(baseline, random_transformed)
            with self.assertRaisesRegex(tp.SpikeError, "count must be positive"):
                hswap.build_random_swaps_document(
                    source,
                    0,
                    "hidden-random-test-v1",
                )

            invalid_order = temp / "invalid-hidden-order.json"
            invalid_document = dict(order_document)
            invalid_document["new_to_old"] = list(order_document["new_to_old"])
            invalid_document["new_to_old"][1] = 31
            invalid_order.write_text(
                json.dumps(invalid_document) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(tp.SpikeError, "duplicates original"):
                hp.load_explicit_hidden_map(invalid_order, plan, source=source)

            wrong_source = temp / "wrong-source-hidden-order.json"
            wrong_source_document = dict(order_document)
            wrong_source_document["source_sha256"] = "0" * 64
            wrong_source.write_text(
                json.dumps(wrong_source_document) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(tp.SpikeError, "source SHA-256 mismatch"):
                hp.load_explicit_hidden_map(wrong_source, plan, source=source)

    def test_llama_residual_basis_fixture_is_exact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            source = temp / "source.mgw"
            permuted = temp / "permuted.mgw"
            restored = temp / "restored.mgw"
            tampered = temp / "tampered.mgw"
            key = temp / "test-key.bin"
            key.write_bytes(b"Llama residual hidden basis fixture key v1")
            attention_test.AttentionHeadPermutationTests.write_gqa_fixture(source)

            plan = hp.discover_hidden_plan(tp.parse_mgw(source))
            self.assertEqual(plan.family, "llama")
            self.assertEqual(plan.hidden_dim, 16)
            self.assertEqual(len(plan.column_tensors), 12)
            self.assertEqual(len(plan.row_tensors), 4)
            self.assertEqual(len(plan.vector_tensors), 5)
            self.assertEqual(len(plan.tensors), 21)

            original_numpy = hp.matrix_io.np
            hp.matrix_io.np = None
            try:
                hp.convert_hidden(source, permuted, key)
                hp.verify_hidden(source, permuted, key)
                hp.convert_hidden(permuted, restored, key, inverse=True)
            finally:
                hp.matrix_io.np = original_numpy
            self.assertEqual(source.read_bytes(), restored.read_bytes())

            for tokens in ([0, 2, 4], [7, 1, 9, 3]):
                self.assertEqual(
                    self.fixture_forward(source, list(tokens)),
                    self.fixture_forward(permuted, list(tokens)),
                )

            shutil.copyfile(permuted, tampered)
            with tampered.open("r+b") as file_obj:
                # Reserved header byte: parseable, but outside all weight tensors.
                file_obj.seek(40)
                original = file_obj.read(1)
                file_obj.seek(40)
                file_obj.write(bytes([original[0] ^ 1]))
            with self.assertRaisesRegex(
                tp.SpikeError,
                "outside hidden-basis weight tensors",
            ):
                hp.verify_hidden(source, tampered, key)

    def test_tied_lm_head_is_supported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "tied.mgw"
            attention_test.AttentionHeadPermutationTests.write_gqa_fixture(
                source,
                num_layers=1,
                lm_head_tied=True,
            )
            info = tp.parse_mgw(source)
            plan = hp.discover_hidden_plan(info)
            self.assertTrue(info.lm_head_tied)
            self.assertNotIn(
                "lm_head.weight",
                {tensor.name for tensor in plan.column_tensors},
            )


if __name__ == "__main__":
    unittest.main()
