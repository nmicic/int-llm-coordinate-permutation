#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

"""Verify a model containing vocabulary, MLP, and attention permutations.

The three transformations act on disjoint tensors.  This verifier compares a
composed checkpoint directly with the original: every transformed row or
column must come from its prescribed source coordinate, and every byte outside
the union of those tensors must remain identical.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.attention_head_permutation import (  # noqa: E402
    attention_permutation as ap,
)
from experiments.mlp_neuron_permutation import mlp_permutation as mp  # noqa: E402
from token_permutation import (  # noqa: E402
    SpikeError,
    complement_spans,
    hash_equal_regions,
    load_map,
    parse_mgw,
    vocabulary_tensors,
)


def _check_disjoint(tensors) -> None:
    spans = sorted(
        (tensor.data_offset, tensor.data_offset + tensor.byte_size, tensor.name)
        for tensor in tensors
    )
    names: set[str] = set()
    previous_end = -1
    previous_name = ""
    for begin, end, name in spans:
        if name in names:
            raise SpikeError(f"transformation tensor listed twice: {name}")
        names.add(name)
        if begin < previous_end:
            raise SpikeError(
                f"transformation tensors overlap: {previous_name} and {name}"
            )
        previous_end = end
        previous_name = name


def verify_combined(
    source: Path,
    destination: Path,
    map_path: Path,
    mlp_key_path: Path,
    attention_key_path: Path,
) -> None:
    source_info = parse_mgw(source)
    destination_info = parse_mgw(destination)
    if source_info.size != destination_info.size:
        raise SpikeError("source/destination size mismatch")
    if source_info.tensors != destination_info.tensors:
        raise SpikeError("source/destination tensor indexes differ")

    source_config = ap.read_attention_config(source)
    if source_config != ap.read_attention_config(destination):
        raise SpikeError("source/destination model configs differ")
    token_map = load_map(map_path)
    if token_map.vocab_size != source_info.vocab_size:
        raise SpikeError("token-map vocabulary does not match source model")
    mlp_key = mlp_key_path.read_bytes()
    attention_key = attention_key_path.read_bytes()
    if not mlp_key:
        raise SpikeError("MLP key file is empty")
    if not attention_key:
        raise SpikeError("attention key file is empty")

    vocab_targets = vocabulary_tensors(source_info)
    mlp_plans = mp.discover_mlp_plans(source_info)
    attention_plans = ap.discover_attention_plans(
        source_info, source_config
    )
    transformed = [
        *vocab_targets,
        *(tensor for plan in mlp_plans for tensor in plan.tensors),
        *(tensor for plan in attention_plans for tensor in plan.tensors),
    ]
    _check_disjoint(transformed)

    transformed_bytes = sum(tensor.byte_size for tensor in transformed)
    unchanged_bytes = source_info.size - transformed_bytes
    moved_axis_bytes = 0

    print(f"source:                 {source}")
    print(f"destination:            {destination}")
    print(f"model bytes:            {source_info.size:,}")
    print(f"transformed tensors:    {len(transformed):,}")
    print(f"transformed scope:      {transformed_bytes:,} bytes")
    print(f"outside transform:      {unchanged_bytes:,} bytes")
    print(
        f"scope coverage:         "
        f"{100.0 * transformed_bytes / source_info.size:.6f}%"
    )
    print(f"token map id:           {token_map.key_id.hex()}")
    print(
        f"MLP key id:             "
        f"{hashlib.sha256(mlp_key).hexdigest()[:32]}"
    )
    print(
        f"attention key id:       "
        f"{hashlib.sha256(attention_key).hexdigest()[:32]}"
    )

    source_fd = os.open(source, os.O_RDONLY)
    destination_fd = os.open(destination, os.O_RDONLY)
    try:
        moved_tokens = sum(
            old != new
            for old, new in enumerate(token_map.old_to_new)
        )
        for tensor in vocab_targets:
            ap._verify_rows(
                source,
                destination,
                source_fd,
                destination_fd,
                tensor,
                token_map.new_to_old,
            )
            moved_axis_bytes += moved_tokens * tensor.shape1 * 8
            print(
                f"PASS vocabulary rows: {tensor.name} "
                f"({tensor.shape0:,})"
            )

        for plan in mlp_plans:
            layer_map = mp.derive_layer_map(mlp_key, plan)
            indices = mp.source_indices(layer_map, False)
            moved = sum(
                old != new
                for old, new in enumerate(layer_map.old_to_new)
            )
            for tensor in plan.row_tensors:
                ap._verify_rows(
                    source,
                    destination,
                    source_fd,
                    destination_fd,
                    tensor,
                    indices,
                )
                moved_axis_bytes += moved * tensor.shape1 * 8
                print(f"PASS MLP rows: {tensor.name} ({tensor.shape0:,})")
            ap._verify_columns(
                source,
                destination,
                source_fd,
                destination_fd,
                plan.column_tensor,
                indices,
            )
            moved_axis_bytes += moved * plan.column_tensor.shape0 * 8
            print(
                f"PASS MLP columns: {plan.column_tensor.name} "
                f"({plan.column_tensor.shape1:,})"
            )

        for plan in attention_plans:
            maps = ap.derive_head_maps(attention_key, plan)
            q_indices = ap.expanded_source_indices(
                maps.q_old_to_new, source_config.head_dim, False
            )
            kv_indices = ap.expanded_source_indices(
                maps.kv_old_to_new, source_config.head_dim, False
            )
            moved_q = sum(
                old != new
                for old, new in enumerate(maps.q_old_to_new)
            )
            moved_kv = sum(
                old != new
                for old, new in enumerate(maps.kv_old_to_new)
            )
            for tensor, indices in (
                (plan.q_tensor, q_indices),
                (plan.k_tensor, kv_indices),
                (plan.v_tensor, kv_indices),
            ):
                ap._verify_rows(
                    source,
                    destination,
                    source_fd,
                    destination_fd,
                    tensor,
                    indices,
                )
                moved_heads = moved_q if tensor is plan.q_tensor else moved_kv
                moved_axis_bytes += (
                    moved_heads * source_config.head_dim * tensor.shape1 * 8
                )
                print(
                    f"PASS attention head rows: {tensor.name} "
                    f"({tensor.shape0 // source_config.head_dim:,} heads)"
                )
            ap._verify_columns(
                source,
                destination,
                source_fd,
                destination_fd,
                plan.o_tensor,
                q_indices,
            )
            moved_axis_bytes += (
                moved_q
                * source_config.head_dim
                * plan.o_tensor.shape0
                * 8
            )
            print(
                f"PASS attention head columns: {plan.o_tensor.name} "
                f"({source_config.num_heads:,} heads)"
            )

        unchanged_spans = complement_spans(
            source_info.size,
            ((tensor.data_offset, tensor.byte_size) for tensor in transformed),
        )
        source_hash, destination_hash = hash_equal_regions(
            source_fd, destination_fd, unchanged_spans
        )
        if source_hash != destination_hash:
            raise SpikeError("bytes outside all transformed tensors differ")
        print(f"PASS unchanged bytes: sha256 {source_hash}")
        print(
            f"non-fixed-axis scope:  {moved_axis_bytes:,} bytes "
            f"({100.0 * moved_axis_bytes / source_info.size:.6f}%)"
        )
    finally:
        os.close(destination_fd)
        os.close(source_fd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--combined", type=Path, required=True)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--mlp-key-file", type=Path, required=True)
    parser.add_argument("--attention-key-file", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    verify_combined(
        args.source,
        args.combined,
        args.map,
        args.mlp_key_file,
        args.attention_key_file,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, SpikeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
