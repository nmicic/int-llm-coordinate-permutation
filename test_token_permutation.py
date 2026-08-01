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

import compare_runs
import safetensors_permutation as sp
import token_permutation as tp


class TokenPermutationTests(unittest.TestCase):
    @staticmethod
    def write_fixture(path: Path, vocab_size: int = 17, hidden_dim: int = 5) -> None:
        tensors = [
            ("model.embed_tokens.weight", vocab_size, hidden_dim),
            ("model.norm.weight", hidden_dim, 0),
            ("lm_head.weight", vocab_size, hidden_dim),
        ]
        index_offset = tp.MGW_HEADER.size + tp.MGW_CONFIG.size
        data_offset = index_offset + len(tensors) * tp.MGW_INDEX.size
        data_offset = (data_offset + 7) & ~7
        offsets = []
        cursor = data_offset
        for _name, shape0, shape1 in tensors:
            elements = shape0 if shape1 == 0 else shape0 * shape1
            offsets.append(cursor)
            cursor += elements * 8

        header = tp.MGW_HEADER.pack(
            tp.MGW_MAGIC,
            tp.MGW_VERSION,
            tp.MGW_ENDIAN_TAG,
            len(tensors),
            index_offset,
            data_offset,
            bytes(32),
        )
        config = [0] * 16
        config[0] = hidden_dim
        config[6] = vocab_size
        config[9] = 0
        with path.open("wb") as file_obj:
            file_obj.write(header)
            file_obj.write(tp.MGW_CONFIG.pack(*config))
            for (name, shape0, shape1), offset in zip(tensors, offsets):
                ndims = 1 if shape1 == 0 else 2
                elements = shape0 if ndims == 1 else shape0 * shape1
                raw_name = name.encode("ascii").ljust(64, b"\0")
                file_obj.write(
                    tp.MGW_INDEX.pack(
                        raw_name,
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
                    tensor_index * 1_000_000 + element
                    for element in range(elements)
                ]
                file_obj.write(struct.pack(f"<{elements}q", *values))

    @staticmethod
    def write_safetensors_fixture(
        path: Path, vocab_size: int = 17, hidden_dim: int = 5
    ) -> None:
        payloads = [
            (
                "model.embed_tokens.weight",
                "BF16",
                [vocab_size, hidden_dim],
                struct.pack(
                    f"<{vocab_size * hidden_dim}H",
                    *range(vocab_size * hidden_dim),
                ),
            ),
            (
                "model.norm.weight",
                "F32",
                [hidden_dim],
                struct.pack(f"<{hidden_dim}I", *range(100, 100 + hidden_dim)),
            ),
            (
                "lm_head.weight",
                "F16",
                [vocab_size, hidden_dim],
                struct.pack(
                    f"<{vocab_size * hidden_dim}H",
                    *range(1000, 1000 + vocab_size * hidden_dim),
                ),
            ),
        ]
        header: dict[str, object] = {"__metadata__": {"fixture": "true"}}
        cursor = 0
        for name, dtype, shape, payload in payloads:
            header[name] = {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [cursor, cursor + len(payload)],
            }
            cursor += len(payload)
        encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
        encoded += b" " * (-len(encoded) % 8)
        with path.open("wb") as file_obj:
            file_obj.write(sp.SAFETENSORS_LENGTH.pack(len(encoded)))
            file_obj.write(encoded)
            for _name, _dtype, _shape, payload in payloads:
                file_obj.write(payload)

    def test_map_is_deterministic_bijection(self) -> None:
        first = tp.generate_map(32000, b"test key")
        second = tp.generate_map(32000, b"test key")
        different = tp.generate_map(32000, b"different key")
        self.assertEqual(first, second)
        self.assertNotEqual(first.old_to_new, different.old_to_new)
        tp.validate_bijection(first)
        self.assertEqual(
            list(range(first.vocab_size)),
            [
                first.new_to_old[first.old_to_new[old_id]]
                for old_id in range(first.vocab_size)
            ],
        )

    def test_map_generation_has_stable_published_vector(self) -> None:
        token_map = tp.generate_map(16, b"published test vector")
        self.assertEqual(token_map.key_id.hex(), "0bfd213d2ac44c64bb2d8d2997c843aa")
        self.assertEqual(
            token_map.old_to_new,
            (3, 7, 11, 6, 13, 12, 0, 2, 10, 4, 15, 1, 9, 14, 5, 8),
        )
        self.assertEqual(
            token_map.new_to_old,
            (6, 11, 7, 0, 9, 14, 3, 1, 15, 12, 8, 2, 5, 4, 13, 10),
        )

    def test_map_file_round_trip(self) -> None:
        token_map = tp.generate_map(257, b"file round trip")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.tpmap"
            tp.write_map(path, token_map)
            self.assertEqual(tp.load_map(path), token_map)
            self.assertEqual(path.stat().st_mode & 0o077, 0)

            corrupted = bytearray(path.read_bytes())
            corrupted[32] ^= 1  # payload digest in the TPMAP1 header
            corrupt_path = Path(directory) / "corrupt.tpmap"
            corrupt_path.write_bytes(corrupted)
            with self.assertRaisesRegex(tp.SpikeError, "digest mismatch"):
                tp.load_map(corrupt_path)

    def test_model_row_identity(self) -> None:
        """E'[P(i)] == E[i] and H'[P(i)] == H[i]."""
        token_map = tp.generate_map(31, b"row identity")
        embedding = [(old_id, column) for old_id in range(31) for column in range(7)]
        head = [(old_id, column, -1) for old_id in range(31) for column in range(7)]
        permuted_embedding = [None] * len(embedding)
        permuted_head = [None] * len(head)
        for old_id, new_id in enumerate(token_map.old_to_new):
            for column in range(7):
                permuted_embedding[new_id * 7 + column] = embedding[old_id * 7 + column]
                permuted_head[new_id * 7 + column] = head[old_id * 7 + column]
        for old_id, new_id in enumerate(token_map.old_to_new):
            self.assertEqual(
                permuted_embedding[new_id * 7 : (new_id + 1) * 7],
                embedding[old_id * 7 : (old_id + 1) * 7],
            )
            self.assertEqual(
                permuted_head[new_id * 7 : (new_id + 1) * 7],
                head[old_id * 7 : (old_id + 1) * 7],
            )

    def test_binary_mgw_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mgw"
            destination = root / "permuted.mgw"
            map_path = root / "map.tpmap"
            self.write_fixture(source)
            token_map = tp.generate_map(17, b"binary fixture")
            tp.write_map(map_path, token_map)
            tp.convert_mgw(source, destination, map_path)
            tp.verify_mgw(source, destination, map_path)

            restored = root / "restored.mgw"
            tp.convert_mgw(destination, restored, map_path, inverse=True)
            self.assertEqual(source.read_bytes(), restored.read_bytes())

            source_info = tp.parse_mgw(source)
            destination_info = tp.parse_mgw(destination)
            self.assertEqual(source_info.tensors, destination_info.tensors)
            norm = next(
                tensor
                for tensor in source_info.tensors
                if tensor.name == "model.norm.weight"
            )
            with source.open("rb") as src, destination.open("rb") as dst:
                src.seek(norm.data_offset)
                dst.seek(norm.data_offset)
                self.assertEqual(src.read(norm.byte_size), dst.read(norm.byte_size))

            with destination.open("r+b") as file_obj:
                file_obj.seek(norm.data_offset)
                original = file_obj.read(1)
                file_obj.seek(norm.data_offset)
                file_obj.write(bytes([original[0] ^ 1]))
            with self.assertRaisesRegex(tp.SpikeError, "non-vocabulary bytes"):
                tp.verify_mgw(source, destination, map_path)

    def test_binary_safetensors_conversion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.safetensors"
            destination = root / "permuted.safetensors"
            restored = root / "restored.safetensors"
            map_path = root / "map.tpmap"
            self.write_safetensors_fixture(source)
            token_map = tp.generate_map(17, b"safetensors fixture")
            tp.write_map(map_path, token_map)

            info = sp.parse_safetensors(source)
            targets = sp.vocabulary_tensors(info, token_map.vocab_size)
            self.assertEqual(
                [(tensor.name, tensor.dtype) for tensor in targets],
                [
                    ("model.embed_tokens.weight", "BF16"),
                    ("lm_head.weight", "F16"),
                ],
            )

            sp.convert_safetensors(source, destination, map_path)
            sp.verify_safetensors(source, destination, map_path)
            sp.convert_safetensors(
                destination, restored, map_path, inverse=True
            )
            self.assertEqual(source.read_bytes(), restored.read_bytes())

            norm = next(
                tensor
                for tensor in info.tensors
                if tensor.name == "model.norm.weight"
            )
            with destination.open("r+b") as file_obj:
                file_obj.seek(norm.data_offset)
                original = file_obj.read(1)
                file_obj.seek(norm.data_offset)
                file_obj.write(bytes([original[0] ^ 1]))
            with self.assertRaisesRegex(tp.SpikeError, "non-vocabulary bytes"):
                sp.verify_safetensors(source, destination, map_path)

    def test_c_loader_checks_payload_digest(self) -> None:
        compiler = shutil.which(os.environ.get("CC", "cc"))
        if compiler is None:
            self.skipTest("C compiler is unavailable")
        root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            executable = temp / "test_token_map"
            subprocess.run(
                [
                    compiler,
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    str(root),
                    str(root / "test_token_map.c"),
                    "-o",
                    str(executable),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            token_map = tp.generate_map(257, b"C loader round trip")
            valid_path = temp / "valid.tpmap"
            tp.write_map(valid_path, token_map)
            valid = subprocess.run(
                [str(executable), str(valid_path), "257"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(valid.returncode, 0, valid.stderr)

            corrupted = bytearray(valid_path.read_bytes())
            corrupted[32] ^= 1
            corrupt_path = temp / "corrupt.tpmap"
            corrupt_path.write_bytes(corrupted)
            invalid = subprocess.run(
                [str(executable), str(corrupt_path), "257"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("payload SHA-256 mismatch", invalid.stderr)


class CompareRunsTests(unittest.TestCase):
    COMPLETE_LOG = """\
france_capital: 20/20 tokens match
story_beginning: 20/20 tokens match
simple_math: 20/20 tokens match
meaning_of_life: 20/20 tokens match
TOTAL: 80/80 tokens match (100.0%)
PERFECT MATCH — integer output identical to float reference
"""

    def test_complete_logs_compare(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.log"
            path.write_text(self.COMPLETE_LOG, encoding="utf-8")
            self.assertEqual(
                compare_runs.deterministic_output(path),
                self.COMPLETE_LOG.rstrip(),
            )

    def test_empty_or_incomplete_log_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            empty = Path(directory) / "empty.log"
            empty.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incomplete benchmark log"):
                compare_runs.deterministic_output(empty)


if __name__ == "__main__":
    unittest.main()
