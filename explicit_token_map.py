#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

"""Create a TPMAP1 sidecar from an explicit physical token-row order.

The JSON input uses this orientation:

    new_to_old[new_physical_id] = old_logical_id

The order must contain every ID in ``[0, vocab_size)`` exactly once.  This tool
only creates vocabulary maps; the existing TPMAP converters and verifiers apply
the resulting map to MGW or SafeTensors checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import token_permutation as tp


ORDER_FORMAT = "int-llm-token-order-v1"
ORDER_ID_DOMAIN = b"int-llm-explicit-token-order-v1\0"


def load_explicit_order(path: Path, vocab_size: int) -> tp.TokenMap:
    if vocab_size <= 1 or vocab_size > 0xFFFFFFFF:
        raise tp.SpikeError(f"unsupported vocabulary size {vocab_size}")

    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise tp.SpikeError(f"{path}: invalid UTF-8 JSON: {exc}") from exc

    if not isinstance(document, dict):
        raise tp.SpikeError(f"{path}: top-level JSON value must be an object")
    expected_fields = {"format", "new_to_old"}
    actual_fields = set(document)
    if actual_fields != expected_fields:
        missing = sorted(expected_fields - actual_fields)
        unexpected = sorted(actual_fields - expected_fields)
        details: list[str] = []
        if missing:
            details.append(f"missing fields {missing}")
        if unexpected:
            details.append(f"unexpected fields {unexpected}")
        raise tp.SpikeError(f"{path}: " + "; ".join(details))
    if document["format"] != ORDER_FORMAT:
        raise tp.SpikeError(
            f"{path}: unsupported format {document['format']!r}; "
            f"expected {ORDER_FORMAT!r}"
        )

    values = document["new_to_old"]
    if not isinstance(values, list):
        raise tp.SpikeError(f"{path}: new_to_old must be a JSON array")
    if len(values) != vocab_size:
        raise tp.SpikeError(
            f"{path}: new_to_old length {len(values)} != vocabulary {vocab_size}"
        )

    new_to_old: list[int] = []
    seen = bytearray(vocab_size)
    for new_id, old_id in enumerate(values):
        if type(old_id) is not int:
            raise tp.SpikeError(
                f"{path}: new_to_old[{new_id}] must be an integer"
            )
        if old_id < 0 or old_id >= vocab_size:
            raise tp.SpikeError(
                f"{path}: new_to_old[{new_id}]={old_id} outside "
                f"[0, {vocab_size})"
            )
        if seen[old_id]:
            raise tp.SpikeError(f"{path}: duplicate original token ID {old_id}")
        seen[old_id] = 1
        new_to_old.append(old_id)

    old_to_new = [0] * vocab_size
    for new_id, old_id in enumerate(new_to_old):
        old_to_new[old_id] = new_id

    canonical_order = struct.pack(
        f"<{vocab_size + 1}I", vocab_size, *new_to_old
    )
    order_id = hashlib.sha256(ORDER_ID_DOMAIN + canonical_order).digest()[:16]
    token_map = tp.TokenMap(
        vocab_size=vocab_size,
        key_id=order_id,
        old_to_new=tuple(old_to_new),
        new_to_old=tuple(new_to_old),
    )
    tp.validate_bijection(token_map)
    return token_map


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab", type=int, required=True)
    parser.add_argument("--permutation-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    token_map = load_explicit_order(args.permutation_file, args.vocab)
    tp.write_map(args.output, token_map)
    print(f"created:    {args.output}")
    print(f"vocabulary: {token_map.vocab_size}")
    print(f"order id:   {token_map.key_id.hex()}")
    print(f"map bytes:  {tp.MAP_HEADER.size + token_map.vocab_size * 8:,}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, tp.SpikeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
