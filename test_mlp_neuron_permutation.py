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

from experiments.mlp_neuron_permutation import mlp_permutation as mp
import token_permutation as tp


ROOT = Path(__file__).resolve().parent


class MlpNeuronPermutationTests(unittest.TestCase):
    @staticmethod
    def write_llama_fixture(
        path: Path,
        *,
        hidden_dim: int = 5,
        intermediate_dim: int = 7,
        vocab_size: int = 11,
        num_layers: int = 2,
    ) -> None:
        tensors: list[tuple[str, int, int]] = [
            ("model.embed_tokens.weight", vocab_size, hidden_dim),
            ("model.norm.weight", hidden_dim, 0),
            ("lm_head.weight", vocab_size, hidden_dim),
        ]
        for layer in range(num_layers):
            prefix = f"model.layers.{layer}"
            tensors.extend(
                [
                    (f"{prefix}.self_attn.q_proj.weight", hidden_dim, hidden_dim),
                    (f"{prefix}.mlp.gate_proj.weight", intermediate_dim, hidden_dim),
                    (f"{prefix}.mlp.up_proj.weight", intermediate_dim, hidden_dim),
                    (f"{prefix}.mlp.down_proj.weight", hidden_dim, intermediate_dim),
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
        config[1] = 1
        config[2] = 1
        config[3] = hidden_dim
        config[4] = num_layers
        config[5] = intermediate_dim
        config[6] = vocab_size
        config[7] = 16
        config[9] = 0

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
                    ((tensor_index + 3) * (element + 5)) % 29 - 14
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

    @classmethod
    def llama_fixture_forward(cls, path: Path, x: list[int]) -> list[int]:
        plans = mp.discover_mlp_plans(tp.parse_mgw(path))
        value = x
        for plan in plans:
            prefix = f"model.layers.{plan.layer}.mlp"
            gate = cls.read_matrix(path, f"{prefix}.gate_proj.weight")
            up = cls.read_matrix(path, f"{prefix}.up_proj.weight")
            down = cls.read_matrix(path, f"{prefix}.down_proj.weight")

            gate_out = [sum(a * b for a, b in zip(row, value)) for row in gate]
            up_out = [sum(a * b for a, b in zip(row, value)) for row in up]
            intermediate = [
                (gate_value if gate_value > 0 else 0) * up_value
                for gate_value, up_value in zip(gate_out, up_out)
            ]
            value = [
                sum(a * b for a, b in zip(row, intermediate))
                for row in down
            ]
        return value

    def test_committed_microgpt_checkpoint_is_exact(self) -> None:
        compiler = shutil.which(os.environ.get("CC", "cc"))
        if compiler is None:
            self.skipTest("C compiler is unavailable")

        source = ROOT / "source" / "model.mgw"
        plans = mp.discover_mlp_plans(tp.parse_mgw(source))
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].family, "microgpt")
        self.assertEqual(plans[0].intermediate_dim, 128)
        self.assertEqual(
            sum(tensor.byte_size for tensor in plans[0].tensors),
            65_536,
        )

        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            key = temp / "test-key.bin"
            key.write_bytes(b"committed MicroGPT MLP test key v1")
            permuted = temp / "permuted.mgw"
            restored = temp / "restored.mgw"
            mp.convert_mlp(source, permuted, key)
            mp.verify_mlp(source, permuted, key)
            mp.convert_mlp(permuted, restored, key, inverse=True)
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

    def test_llama_gate_up_down_fixture_is_exact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            source = temp / "source.mgw"
            permuted = temp / "permuted.mgw"
            restored = temp / "restored.mgw"
            tampered = temp / "tampered.mgw"
            key = temp / "test-key.bin"
            key.write_bytes(b"Llama gate up down fixture key v1")
            self.write_llama_fixture(source)

            plans = mp.discover_mlp_plans(tp.parse_mgw(source))
            self.assertEqual(len(plans), 2)
            self.assertTrue(all(plan.family == "llama" for plan in plans))
            self.assertTrue(all(len(plan.row_tensors) == 2 for plan in plans))

            original_numpy = mp.np
            mp.np = None
            try:
                mp.convert_mlp(source, permuted, key)
                mp.verify_mlp(source, permuted, key)
                mp.convert_mlp(permuted, restored, key, inverse=True)
            finally:
                mp.np = original_numpy
            self.assertEqual(source.read_bytes(), restored.read_bytes())

            for value in (
                [1, 2, 3, 4, 5],
                [-3, 0, 7, -2, 1],
                [11, -5, 2, 0, -9],
            ):
                self.assertEqual(
                    self.llama_fixture_forward(source, value),
                    self.llama_fixture_forward(permuted, value),
                )

            shutil.copyfile(permuted, tampered)
            info = tp.parse_mgw(source)
            attention = next(
                tensor
                for tensor in info.tensors
                if tensor.name == "model.layers.0.self_attn.q_proj.weight"
            )
            with tampered.open("r+b") as file_obj:
                file_obj.seek(attention.data_offset)
                original = file_obj.read(1)
                file_obj.seek(attention.data_offset)
                file_obj.write(bytes([original[0] ^ 1]))
            with self.assertRaisesRegex(
                tp.SpikeError, "outside transformed MLP tensors"
            ):
                mp.verify_mlp(source, tampered, key)


if __name__ == "__main__":
    unittest.main()
