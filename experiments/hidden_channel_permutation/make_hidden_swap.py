#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

"""Create a source-bound explicit global hidden-coordinate order."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.hidden_channel_permutation import hidden_permutation as hp  # noqa: E402
from token_permutation import SpikeError, parse_mgw  # noqa: E402


RANDOM_SWAP_DOMAIN = b"int-llm-hidden-random-transpositions-v1\0"
RANDOM_SWAP_ALGORITHM = "sha256-rejection-v1"


def _base_document(
    source: Path,
    new_to_old: list[int],
    metadata: dict[str, object],
) -> dict[str, object]:
    plan = hp.discover_hidden_plan(parse_mgw(source))
    if len(new_to_old) != plan.hidden_dim:
        raise SpikeError("internal hidden-order length differs from checkpoint")
    return {
        "format": hp.HIDDEN_ORDER_FORMAT,
        "source_sha256": hp._sha256_file(source),
        "family": plan.family,
        "hidden_dim": plan.hidden_dim,
        "new_to_old": new_to_old,
        "metadata": {
            **metadata,
            "meaning": "new_to_old[new_physical_coordinate] = old_coordinate",
        },
    }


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
    return _base_document(
        source,
        new_to_old,
        {
            "operation": "transposition",
            "coordinates": [left, right],
        },
    )


def _uniform_below(
    seed: bytes,
    counter: int,
    bound: int,
) -> tuple[int, int]:
    if bound <= 0:
        raise AssertionError("bound must be positive")
    modulus = 1 << 256
    limit = modulus - modulus % bound
    while True:
        digest = hashlib.sha256(
            RANDOM_SWAP_DOMAIN
            + len(seed).to_bytes(8, "little")
            + seed
            + counter.to_bytes(8, "little")
        ).digest()
        counter += 1
        value = int.from_bytes(digest, "little")
        if value < limit:
            return value % bound, counter


def build_random_swaps_document(
    source: Path,
    swaps: int,
    seed: str,
) -> dict[str, object]:
    plan = hp.discover_hidden_plan(parse_mgw(source))
    if swaps <= 0:
        raise SpikeError("random swap count must be positive")
    seed_bytes = seed.encode("utf-8")
    if not seed_bytes:
        raise SpikeError("random swap seed must not be empty")

    new_to_old = list(range(plan.hidden_dim))
    counter = 0
    for _iteration in range(swaps):
        left, counter = _uniform_below(seed_bytes, counter, plan.hidden_dim)
        compressed_right, counter = _uniform_below(
            seed_bytes,
            counter,
            plan.hidden_dim - 1,
        )
        right = (
            compressed_right
            if compressed_right < left
            else compressed_right + 1
        )
        new_to_old[left], new_to_old[right] = (
            new_to_old[right],
            new_to_old[left],
        )

    moved = sum(
        physical != logical
        for physical, logical in enumerate(new_to_old)
    )
    return _base_document(
        source,
        new_to_old,
        {
            "operation": "random-transpositions",
            "algorithm": RANDOM_SWAP_ALGORITHM,
            "random_swaps": swaps,
            "seed": seed,
            "seed_sha256": hashlib.sha256(seed_bytes).hexdigest(),
            "moved_coordinates": moved,
        },
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--left", type=int)
    parser.add_argument("--right", type=int)
    parser.add_argument(
        "--random-swaps",
        "--swaps",
        type=int,
        help="compose N deterministic random transpositions into one order",
    )
    parser.add_argument(
        "--seed",
        help="UTF-8 seed recorded in random-transposition metadata",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    random_mode = args.random_swaps is not None
    exact_mode = args.left is not None or args.right is not None
    if random_mode == exact_mode:
        raise SpikeError(
            "choose either --left/--right or --random-swaps/--seed"
        )
    if random_mode:
        if args.seed is None:
            raise SpikeError("--seed is required with --random-swaps")
        document = build_random_swaps_document(
            args.input,
            args.random_swaps,
            args.seed,
        )
    else:
        if args.left is None or args.right is None:
            raise SpikeError("--left and --right must be provided together")
        if args.seed is not None:
            raise SpikeError("--seed is only valid with --random-swaps")
        document = build_swap_document(args.input, args.left, args.right)
    try:
        with args.output.open("x", encoding="utf-8") as file_obj:
            json.dump(document, file_obj, indent=2)
            file_obj.write("\n")
    except FileExistsError as exc:
        raise SpikeError(f"refusing to overwrite existing output: {args.output}") from exc
    print(f"wrote:       {args.output}")
    print(f"source:      {args.input}")
    if random_mode:
        metadata = document["metadata"]
        print(f"random swaps:{args.random_swaps:>10}")
        print(
            f"moved:       {metadata['moved_coordinates']}/"
            f"{document['hidden_dim']} coordinates"
        )
        print(f"seed sha256: {metadata['seed_sha256']}")
    else:
        print(f"coordinates: {args.left} <-> {args.right}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, SpikeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
