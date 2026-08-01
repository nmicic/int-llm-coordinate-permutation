#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

"""Compare deterministic model-output lines from two llama_int logs."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


PREFIXES = (
    "Tokens:",
    "Top-1 token",
    "Logit stats:",
    "france_capital:",
    "story_beginning:",
    "simple_math:",
    "meaning_of_life:",
    "TOTAL:",
    "PERFECT MATCH",
)

REQUIRED_PREFIXES = (
    "france_capital:",
    "story_beginning:",
    "simple_math:",
    "meaning_of_life:",
    "TOTAL:",
    "PERFECT MATCH",
)


def deterministic_output(path: Path) -> str:
    selected = [
        stripped
        for line in path.read_text(encoding="utf-8").splitlines()
        if (stripped := line.strip()).startswith(PREFIXES)
    ]
    missing = [
        prefix
        for prefix in REQUIRED_PREFIXES
        if not any(line.startswith(prefix) for line in selected)
    ]
    if missing:
        raise ValueError(
            f"{path}: incomplete benchmark log; missing " + ", ".join(missing)
        )
    return "\n".join(selected)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("permuted", type=Path)
    args = parser.parse_args()

    try:
        baseline = deterministic_output(args.baseline)
        permuted = deterministic_output(args.permuted)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 2
    baseline_hash = hashlib.sha256(baseline.encode()).hexdigest()
    permuted_hash = hashlib.sha256(permuted.encode()).hexdigest()
    print(f"baseline: {baseline_hash}")
    print(f"permuted: {permuted_hash}")
    if baseline != permuted:
        print("MISMATCH")
        return 1
    print("MATCH")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
