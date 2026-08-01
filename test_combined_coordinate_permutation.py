#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

import shutil
import tempfile
import unittest
from pathlib import Path

from experiments.attention_head_permutation import attention_permutation as ap
from experiments.combined_coordinate_permutation import all_axis_verify as aav
from experiments.combined_coordinate_permutation import combined_verify as cv
from experiments.hidden_channel_permutation import hidden_permutation as hp
from experiments.mlp_neuron_permutation import mlp_permutation as mp
import test_attention_head_permutation as attention_test
import test_hidden_channel_permutation as hidden_test
import token_permutation as tp


class CombinedCoordinatePermutationTests(unittest.TestCase):
    def test_direct_combined_verifier_and_tamper_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            source = temp / "source.mgw"
            mlp_model = temp / "mlp.mgw"
            internal_model = temp / "mlp-attention.mgw"
            combined_model = temp / "combined.mgw"
            tampered = temp / "tampered.mgw"
            mlp_key = temp / "mlp-key.bin"
            attention_key = temp / "attention-key.bin"
            map_path = temp / "token.tpmap"

            attention_test.AttentionHeadPermutationTests.write_gqa_fixture(source)
            mlp_key.write_bytes(b"combined fixture MLP key v1")
            attention_key.write_bytes(b"combined fixture attention key v1")
            info = tp.parse_mgw(source)
            tp.write_map(
                map_path,
                tp.generate_map(
                    info.vocab_size,
                    b"combined fixture vocabulary key v1",
                ),
            )

            mp.convert_mlp(source, mlp_model, mlp_key)
            ap.convert_attention(
                mlp_model,
                internal_model,
                attention_key,
            )
            tp.convert_mgw(internal_model, combined_model, map_path)
            cv.verify_combined(
                source,
                combined_model,
                map_path,
                mlp_key,
                attention_key,
            )

            shutil.copyfile(combined_model, tampered)
            unrelated = next(
                tensor
                for tensor in info.tensors
                if tensor.name == "model.norm.weight"
            )
            with tampered.open("r+b") as file_obj:
                file_obj.seek(unrelated.data_offset)
                original = file_obj.read(1)
                file_obj.seek(unrelated.data_offset)
                file_obj.write(bytes([original[0] ^ 1]))
            with self.assertRaisesRegex(
                tp.SpikeError,
                "outside all transformed tensors",
            ):
                cv.verify_combined(
                    source,
                    tampered,
                    map_path,
                    mlp_key,
                    attention_key,
                )

    def test_all_tensor_axes_and_boundary_mapping_are_exact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            source = temp / "source.mgw"
            mlp_model = temp / "mlp.mgw"
            internal_model = temp / "mlp-attention.mgw"
            boundary_model = temp / "vocab-mlp-attention.mgw"
            all_axis_model = temp / "all-axis.mgw"
            tampered = temp / "tampered.mgw"
            mlp_key = temp / "mlp-key.bin"
            attention_key = temp / "attention-key.bin"
            hidden_key = temp / "hidden-key.bin"
            map_path = temp / "token.tpmap"

            attention_test.AttentionHeadPermutationTests.write_gqa_fixture(source)
            mlp_key.write_bytes(b"all-axis fixture MLP key v1")
            attention_key.write_bytes(b"all-axis fixture attention key v1")
            hidden_key.write_bytes(b"all-axis fixture hidden key v1")
            info = tp.parse_mgw(source)
            token_map = tp.generate_map(
                info.vocab_size,
                b"all-axis fixture vocabulary key v1",
            )
            tp.write_map(map_path, token_map)

            mp.convert_mlp(source, mlp_model, mlp_key)
            ap.convert_attention(mlp_model, internal_model, attention_key)
            tp.convert_mgw(internal_model, boundary_model, map_path)
            hp.convert_hidden(boundary_model, all_axis_model, hidden_key)

            original_numpy = aav.ap.np
            aav.ap.np = None
            try:
                aav.verify_all_axes(
                    source,
                    all_axis_model,
                    map_path,
                    mlp_key,
                    attention_key,
                    hidden_key,
                )
            finally:
                aav.ap.np = original_numpy

            for original_tokens in ([0, 2, 4], [7, 1, 9, 3]):
                expected = hidden_test.HiddenChannelPermutationTests.fixture_forward(
                    source,
                    list(original_tokens),
                )
                physical_tokens = [
                    token_map.old_to_new[token] for token in original_tokens
                ]
                physical_logits = (
                    hidden_test.HiddenChannelPermutationTests.fixture_forward(
                        all_axis_model,
                        physical_tokens,
                    )
                )
                restored_logits = [
                    [
                        logits[token_map.old_to_new[old_id]]
                        for old_id in range(token_map.vocab_size)
                    ]
                    for logits in physical_logits
                ]
                self.assertEqual(expected, restored_logits)

            shutil.copyfile(all_axis_model, tampered)
            with tampered.open("r+b") as file_obj:
                file_obj.seek(40)
                original = file_obj.read(1)
                file_obj.seek(40)
                file_obj.write(bytes([original[0] ^ 1]))
            with self.assertRaisesRegex(
                tp.SpikeError,
                "outside all weight tensors",
            ):
                aav.verify_all_axes(
                    source,
                    tampered,
                    map_path,
                    mlp_key,
                    attention_key,
                    hidden_key,
                )


if __name__ == "__main__":
    unittest.main()
