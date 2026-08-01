#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import explicit_token_map as etm
import token_permutation as tp


class ExplicitTokenMapTests(unittest.TestCase):
    def test_cli_creates_compatible_map_and_refuses_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            order_path = root / "order.json"
            map_path = root / "order.tpmap"
            order_path.write_text(
                json.dumps(
                    {
                        "format": etm.ORDER_FORMAT,
                        "new_to_old": [2, 0, 3, 1],
                    }
                ),
                encoding="utf-8",
            )
            command = [
                sys.executable,
                str(Path(etm.__file__).resolve()),
                "--vocab",
                "4",
                "--permutation-file",
                str(order_path),
                "--output",
                str(map_path),
            ]
            created = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(created.returncode, 0, created.stderr)

            token_map = tp.load_map(map_path)
            self.assertEqual(token_map.new_to_old, (2, 0, 3, 1))
            self.assertEqual(token_map.old_to_new, (1, 3, 0, 2))
            self.assertEqual(
                token_map.key_id.hex(), "f646fb9f04cde56220d6ba1a65215d25"
            )
            self.assertEqual(map_path.stat().st_mode & 0o077, 0)

            repeated = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn("refusing to overwrite existing map", repeated.stderr)

    def test_invalid_explicit_orders_are_rejected(self) -> None:
        cases = [
            (
                {"format": "wrong", "new_to_old": [0, 1, 2]},
                "unsupported format",
            ),
            (
                {"format": etm.ORDER_FORMAT, "new_to_old": [0, 1]},
                "length 2 != vocabulary 3",
            ),
            (
                {"format": etm.ORDER_FORMAT, "new_to_old": [0, 1, 1]},
                "duplicate original token ID 1",
            ),
            (
                {"format": etm.ORDER_FORMAT, "new_to_old": [0, 1, 3]},
                r"outside \[0, 3\)",
            ),
            (
                {"format": etm.ORDER_FORMAT, "new_to_old": [0, True, 2]},
                "must be an integer",
            ),
            (
                {
                    "format": etm.ORDER_FORMAT,
                    "new_to_old": [0, 1, 2],
                    "old_to_new": [0, 1, 2],
                },
                "unexpected fields",
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "order.json"
            for document, message in cases:
                with self.subTest(message=message):
                    path.write_text(json.dumps(document), encoding="utf-8")
                    with self.assertRaisesRegex(tp.SpikeError, message):
                        etm.load_explicit_order(path, 3)


if __name__ == "__main__":
    unittest.main()
