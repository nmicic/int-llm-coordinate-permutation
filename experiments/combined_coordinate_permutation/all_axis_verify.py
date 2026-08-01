#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

"""Directly verify all composed vocabulary/MLP/attention/hidden axes.

Each TinyLlama matrix can carry two independent coordinate permutations at
once.  For example, Q has permuted attention-head rows and residual-basis
columns, while down_proj has residual-basis rows and MLP-neuron columns.  This
verifier constructs both prescribed axes for every tensor and compares the
fully composed checkpoint directly with the original.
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
from experiments.hidden_channel_permutation import hidden_permutation as hp  # noqa: E402
from experiments.mlp_neuron_permutation import mlp_permutation as mp  # noqa: E402
from token_permutation import (  # noqa: E402
    COPY_CHUNK,
    SpikeError,
    Tensor,
    complement_spans,
    hash_equal_regions,
    load_map,
    parse_mgw,
    vocabulary_tensors,
)


def _assign_axis(
    assignments: dict[str, tuple[int, ...]],
    tensor: Tensor,
    indices: tuple[int, ...],
    axis: str,
) -> None:
    if tensor.name in assignments:
        raise SpikeError(f"{tensor.name}: duplicate {axis}-axis assignment")
    assignments[tensor.name] = indices


def _chunk_rows(tensor: Tensor) -> int:
    return max(1, COPY_CHUNK // (tensor.shape1 * 8))


def _verify_matrix_axes(
    source: Path,
    destination: Path,
    source_fd: int,
    destination_fd: int,
    tensor: Tensor,
    row_indices: tuple[int, ...],
    column_indices: tuple[int, ...],
) -> None:
    if len(row_indices) != tensor.shape0:
        raise SpikeError(f"{tensor.name}: row-map length mismatch")
    if len(column_indices) != tensor.shape1:
        raise SpikeError(f"{tensor.name}: column-map length mismatch")

    if ap.np is not None:
        src = ap._numpy_matrix(source, tensor, "r")
        dst = ap._numpy_matrix(destination, tensor, "r")
        row_array = ap.np.asarray(row_indices, dtype=ap.np.intp)
        column_array = ap.np.asarray(column_indices, dtype=ap.np.intp)
        chunk_rows = _chunk_rows(tensor)
        for begin in range(0, tensor.shape0, chunk_rows):
            end = min(begin + chunk_rows, tensor.shape0)
            expected = src[row_array[begin:end], :][:, column_array]
            if not ap.np.array_equal(dst[begin:end, :], expected):
                raise SpikeError(
                    f"{tensor.name}: prescribed two-axis permutation differs"
                )
        del dst
        del src
        return

    row_bytes = tensor.shape1 * 8
    for destination_row, source_row in enumerate(row_indices):
        source_data = os.pread(
            source_fd,
            row_bytes,
            tensor.data_offset + source_row * row_bytes,
        )
        destination_data = os.pread(
            destination_fd,
            row_bytes,
            tensor.data_offset + destination_row * row_bytes,
        )
        if len(source_data) != row_bytes or len(destination_data) != row_bytes:
            raise SpikeError(f"short matrix verification read in {tensor.name}")
        for destination_column, source_column in enumerate(column_indices):
            source_begin = source_column * 8
            destination_begin = destination_column * 8
            if (
                source_data[source_begin : source_begin + 8]
                != destination_data[destination_begin : destination_begin + 8]
            ):
                raise SpikeError(
                    f"{tensor.name}: mismatch destination row/column "
                    f"{destination_row}/{destination_column}"
                )


def verify_all_axes(
    source: Path,
    destination: Path,
    map_path: Path,
    mlp_key_path: Path,
    attention_key_path: Path,
    hidden_key_path: Path,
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
    hidden_key = hidden_key_path.read_bytes()
    if not mlp_key or not attention_key or not hidden_key:
        raise SpikeError("one or more coordinate key files are empty")

    row_assignments: dict[str, tuple[int, ...]] = {}
    column_assignments: dict[str, tuple[int, ...]] = {}
    vector_assignments: dict[str, tuple[int, ...]] = {}

    for tensor in vocabulary_tensors(source_info):
        _assign_axis(
            row_assignments,
            tensor,
            token_map.new_to_old,
            "row",
        )

    mlp_plans = mp.discover_mlp_plans(source_info)
    for plan in mlp_plans:
        layer_map = mp.derive_layer_map(mlp_key, plan)
        indices = mp.source_indices(layer_map, False)
        for tensor in plan.row_tensors:
            _assign_axis(row_assignments, tensor, indices, "row")
        _assign_axis(
            column_assignments,
            plan.column_tensor,
            indices,
            "column",
        )

    attention_plans = ap.discover_attention_plans(source_info, source_config)
    for plan in attention_plans:
        maps = ap.derive_head_maps(attention_key, plan)
        q_indices = ap.expanded_source_indices(
            maps.q_old_to_new, source_config.head_dim, False
        )
        kv_indices = ap.expanded_source_indices(
            maps.kv_old_to_new, source_config.head_dim, False
        )
        _assign_axis(row_assignments, plan.q_tensor, q_indices, "row")
        _assign_axis(row_assignments, plan.k_tensor, kv_indices, "row")
        _assign_axis(row_assignments, plan.v_tensor, kv_indices, "row")
        _assign_axis(
            column_assignments,
            plan.o_tensor,
            q_indices,
            "column",
        )

    hidden_plan = hp.discover_hidden_plan(source_info)
    hidden_map = hp.derive_hidden_map(hidden_key, hidden_plan)
    hidden_indices = hp.source_indices(hidden_map, False)
    for tensor in hidden_plan.column_tensors:
        _assign_axis(
            column_assignments,
            tensor,
            hidden_indices,
            "column",
        )
    for tensor in hidden_plan.row_tensors:
        _assign_axis(row_assignments, tensor, hidden_indices, "row")
    for tensor in hidden_plan.vector_tensors:
        _assign_axis(
            vector_assignments,
            tensor,
            hidden_indices,
            "vector",
        )

    by_name = {tensor.name: tensor for tensor in source_info.tensors}
    transformed_names = (
        set(row_assignments)
        | set(column_assignments)
        | set(vector_assignments)
    )
    if transformed_names != {tensor.name for tensor in hidden_plan.tensors}:
        missing = {tensor.name for tensor in hidden_plan.tensors} - transformed_names
        extra = transformed_names - {tensor.name for tensor in hidden_plan.tensors}
        raise SpikeError(
            f"all-axis tensor coverage mismatch; missing={sorted(missing)}, "
            f"extra={sorted(extra)}"
        )

    transformed = [by_name[name] for name in transformed_names]
    transformed_bytes = sum(tensor.byte_size for tensor in transformed)
    non_fixed_axis_elements = 0

    print(f"source:                 {source}")
    print(f"destination:            {destination}")
    print(f"model bytes:            {source_info.size:,}")
    print(f"transformed tensors:    {len(transformed):,}")
    print(f"all weight bytes:       {transformed_bytes:,}")
    print(f"non-weight bytes:       {source_info.size - transformed_bytes:,}")
    print(
        f"file coverage:          "
        f"{100.0 * transformed_bytes / source_info.size:.6f}%"
    )
    print(f"token map id:           {token_map.key_id.hex()}")
    print(f"MLP key id:             {hashlib.sha256(mlp_key).hexdigest()[:32]}")
    print(
        f"attention key id:       "
        f"{hashlib.sha256(attention_key).hexdigest()[:32]}"
    )
    print(
        f"hidden key id:          "
        f"{hashlib.sha256(hidden_key).hexdigest()[:32]}"
    )

    source_fd = os.open(source, os.O_RDONLY)
    destination_fd = os.open(destination, os.O_RDONLY)
    try:
        for tensor in source_info.tensors:
            if tensor.name not in transformed_names:
                continue
            if tensor.ndims == 1:
                indices = vector_assignments.get(tensor.name)
                if indices is None:
                    raise SpikeError(f"{tensor.name}: missing vector assignment")
                hp.verify_vector(
                    source_fd,
                    destination_fd,
                    tensor,
                    indices,
                )
                fixed = sum(
                    destination == source_index
                    for destination, source_index in enumerate(indices)
                )
                non_fixed_axis_elements += tensor.shape0 - fixed
                print(f"PASS vector axis: {tensor.name}")
                continue

            row_indices = row_assignments.get(
                tensor.name, tuple(range(tensor.shape0))
            )
            column_indices = column_assignments.get(
                tensor.name, tuple(range(tensor.shape1))
            )
            _verify_matrix_axes(
                source,
                destination,
                source_fd,
                destination_fd,
                tensor,
                row_indices,
                column_indices,
            )
            fixed_rows = sum(
                destination == source_index
                for destination, source_index in enumerate(row_indices)
            )
            fixed_columns = sum(
                destination == source_index
                for destination, source_index in enumerate(column_indices)
            )
            non_fixed_axis_elements += (
                tensor.num_elements - fixed_rows * fixed_columns
            )
            row_label = "permuted" if tensor.name in row_assignments else "identity"
            column_label = (
                "permuted" if tensor.name in column_assignments else "identity"
            )
            print(
                f"PASS matrix axes: {tensor.name} "
                f"(rows {row_label}, columns {column_label})"
            )

        unchanged_spans = complement_spans(
            source_info.size,
            ((tensor.data_offset, tensor.byte_size) for tensor in transformed),
        )
        source_hash, destination_hash = hash_equal_regions(
            source_fd, destination_fd, unchanged_spans
        )
        if source_hash != destination_hash:
            raise SpikeError("bytes outside all weight tensors differ")
        print(f"PASS non-weight bytes: sha256 {source_hash}")
        non_fixed_axis_bytes = non_fixed_axis_elements * 8
        print(
            f"non-fixed-axis scope:  {non_fixed_axis_bytes:,} bytes "
            f"({100.0 * non_fixed_axis_bytes / source_info.size:.6f}%)"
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
    parser.add_argument("--hidden-key-file", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    verify_all_axes(
        args.source,
        args.combined,
        args.map,
        args.mlp_key_file,
        args.attention_key_file,
        args.hidden_key_file,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, SpikeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
