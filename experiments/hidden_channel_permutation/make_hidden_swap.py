#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

"""Create a source-bound global hidden-coordinate transposition."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.hidden_channel_permutation import hidden_permutation as hp  # noqa: E402
from token_permutation import SpikeError, parse_mgw  # noqa: E402


def build_swap_document(source: Path, left: int, right: int) -> dict[str, object]:
    plan = hp.discover_hidden_plan(parse_mgw(source))
    if left == right:
        raise SpikeError("left and right coordinates must differ")
    for label, coordinate in (("left", left), ("right", right)):
        if coordinate < 0 or coordinate >= plan.hidden_dim:
            raise SpikeError(
                f"{label} coordinate {coordinate} outside [0, {plan.hidden_dim})"
            )

    new_to_old = list(range(plan.hidden_dim))
    new_to_old[left], new_to_old[right] = (
        new_to_old[right],
        new_to_old[left],
    )
    return {
        "format": hp.HIDDEN_ORDER_FORMAT,
        "source_sha256": hp._sha256_file(source),
        "family": plan.family,
        "hidden_dim": plan.hidden_dim,
        "new_to_old": new_to_old,
        "metadata": {
            "operation": "transposition",
            "coordinates": [left, right],
            "meaning": "new_to_old[new_physical_coordinate] = old_coordinate",
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--left", type=int, required=True)
    parser.add_argument("--right", type=int, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    document = build_swap_document(args.input, args.left, args.right)
    try:
        with args.output.open("x", encoding="utf-8") as file_obj:
            json.dump(document, file_obj, indent=2)
            file_obj.write("\n")
    except FileExistsError as exc:
        raise SpikeError(f"refusing to overwrite existing output: {args.output}") from exc
    print(f"wrote:       {args.output}")
    print(f"source:      {args.input}")
    print(f"coordinates: {args.left} <-> {args.right}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, SpikeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
