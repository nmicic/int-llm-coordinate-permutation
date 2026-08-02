#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from experiments.mlp_neuron_permutation import mlp_permutation as mp
from experiments.systematic_mlp_layout import mlp_layout as layout
import token_permutation as tp


ROOT = Path(__file__).resolve().parent


class SystematicMlpLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = ROOT / "source" / "model.mgw"

    def test_derived_orders_are_bijections_and_bound_the_original_score(self) -> None:
        documents = {
            strategy: layout.build_order_document(
                self.source,
                strategy,
                seed="unit-test-seed",
                max_neurons=512,
            )
            for strategy in layout.STRATEGIES
        }
        for strategy, document in documents.items():
            layer = document["layers"][0]
            self.assertEqual(sorted(layer["new_to_old"]), list(range(128)))
            self.assertEqual(document["metadata"]["strategy"], strategy)

        original = int(
            documents["original"]["metadata"]["layer_scores"][0][
                "selected_score"
            ]
        )
        smooth = int(
            documents["smooth"]["metadata"]["layer_scores"][0][
                "selected_score"
            ]
        )
        spread = int(
            documents["spread"]["metadata"]["layer_scores"][0][
                "selected_score"
            ]
        )
        self.assertLess(smooth, original)
        self.assertGreater(spread, original)

    def test_explicit_order_converts_verifies_and_restores(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            order_path = temp / "smooth.json"
            permuted = temp / "permuted.mgw"
            restored = temp / "restored.mgw"
            document = layout.build_order_document(
                self.source,
                "smooth",
                seed="unused",
                max_neurons=512,
            )
            layout.write_json_exclusive(order_path, document)
            mp.convert_mlp(
                self.source,
                permuted,
                permutation_path=order_path,
            )
            mp.verify_mlp(
                self.source,
                permuted,
                permutation_path=order_path,
            )
            mp.convert_mlp(
                permuted,
                restored,
                permutation_path=order_path,
                inverse=True,
            )
            self.assertEqual(self.source.read_bytes(), restored.read_bytes())

    def test_explicit_order_rejects_duplicate_and_wrong_source(self) -> None:
        plans = mp.discover_mlp_plans(tp.parse_mgw(self.source))
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            document = layout.build_order_document(
                self.source,
                "original",
                seed="unused",
                max_neurons=512,
            )
            document["layers"][0]["new_to_old"][1] = 0
            duplicate = temp / "duplicate.json"
            duplicate.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(tp.SpikeError, "duplicates original neuron"):
                mp.load_explicit_layer_maps(
                    duplicate,
                    plans,
                    source=self.source,
                )

            document = layout.build_order_document(
                self.source,
                "original",
                seed="unused",
                max_neurons=512,
            )
            document["source_sha256"] = "0" * 64
            wrong_hash = temp / "wrong-hash.json"
            wrong_hash.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(tp.SpikeError, "source SHA-256 mismatch"):
                mp.load_explicit_layer_maps(
                    wrong_hash,
                    plans,
                    source=self.source,
                )

    def test_build_set_passes_complete_microgpt_oracle(self) -> None:
        if shutil.which(os.environ.get("CC", "cc")) is None:
            self.skipTest("C compiler is unavailable")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "variants"
            layout.build_set(
                self.source,
                output,
                seed="unit-test-seed",
                max_neurons=512,
                microgpt_oracle=True,
            )
            summary = json.loads(
                (output / "summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                [item["name"] for item in summary["variants"]],
                list(layout.STRATEGIES),
            )
            self.assertIn("forwards=216 logits=5832", summary["microgpt_oracle"])
            self.assertEqual(
                (output / "original" / "model.mgw").read_bytes(),
                self.source.read_bytes(),
            )


if __name__ == "__main__":
    unittest.main()
