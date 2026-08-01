#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

"""Exact whole-attention-head permutations for int-llm MGW checkpoints.

The transformation keeps every coordinate inside a head unchanged.  It moves
Q/K/V projection row blocks and compensates by moving the matching O-projection
column blocks.  For grouped-query attention (GQA), complete KV groups move
together and Q heads may additionally move inside their original KV group.

All stored values remain int64_t Q16.48 bytes; this tool performs no arithmetic
on them.  This is an exploratory spike, not an encryption mechanism.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from token_permutation import (  # noqa: E402
    COPY_CHUNK,
    MGW_CONFIG,
    MGW_HEADER,
    MgwInfo,
    SpikeError,
    Tensor,
    complement_spans,
    copy_file,
    generate_map,
    hash_equal_regions,
    parse_mgw,
    pwrite_all,
)

try:
    import numpy as np
except ImportError:  # The toy and synthetic paths have a pure-Python fallback.
    np = None


MICROGPT_PATTERN = re.compile(
    r"^layers\.(\d+)\.attn_(wq|wk|wv|wo)$"
)
LLAMA_PATTERN = re.compile(
    r"^model\.layers\.(\d+)\.self_attn\."
    r"(q_proj|k_proj|v_proj|o_proj)\.weight$"
)


@dataclass(frozen=True)
class AttentionConfig:
    hidden_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    num_layers: int
    rope_theta: int

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def gqa_group(self) -> int:
        return self.num_heads // self.num_kv_heads


@dataclass(frozen=True)
class AttentionPlan:
    family: str
    layer: int
    config: AttentionConfig
    q_tensor: Tensor
    k_tensor: Tensor
    v_tensor: Tensor
    o_tensor: Tensor

    @property
    def tensors(self) -> tuple[Tensor, ...]:
        return (
            self.q_tensor,
            self.k_tensor,
            self.v_tensor,
            self.o_tensor,
        )


@dataclass(frozen=True)
class HeadMaps:
    """Old-to-new maps for Q heads and KV heads."""

    q_old_to_new: tuple[int, ...]
    kv_old_to_new: tuple[int, ...]


def read_attention_config(path: Path) -> AttentionConfig:
    with path.open("rb") as file_obj:
        file_obj.seek(MGW_HEADER.size)
        raw = file_obj.read(MGW_CONFIG.size)
    if len(raw) != MGW_CONFIG.size:
        raise SpikeError(f"{path}: short MGW config")
    values = MGW_CONFIG.unpack(raw)
    config = AttentionConfig(
        hidden_dim=values[0],
        num_heads=values[1],
        num_kv_heads=values[2],
        head_dim=values[3],
        num_layers=values[4],
        rope_theta=values[8],
    )
    if (
        config.hidden_dim <= 0
        or config.num_heads <= 0
        or config.num_kv_heads <= 0
        or config.head_dim <= 0
        or config.num_layers <= 0
    ):
        raise SpikeError(f"{path}: invalid attention configuration {config}")
    if config.hidden_dim != config.num_heads * config.head_dim:
        raise SpikeError(
            f"{path}: hidden_dim is not num_heads * head_dim"
        )
    if config.num_heads % config.num_kv_heads != 0:
        raise SpikeError(
            f"{path}: num_heads is not divisible by num_kv_heads"
        )
    return config


def _require_matrix(tensor: Tensor) -> None:
    if tensor.ndims != 2 or tensor.shape0 <= 0 or tensor.shape1 <= 0:
        raise SpikeError(f"{tensor.name!r} is not a non-empty matrix")


def discover_attention_plans(
    info: MgwInfo,
    config: AttentionConfig | None = None,
) -> tuple[AttentionPlan, ...]:
    if config is None:
        config = read_attention_config(info.path)
    if info.hidden_dim != config.hidden_dim:
        raise SpikeError(f"{info.path}: inconsistent hidden dimension")

    microgpt: dict[int, dict[str, Tensor]] = {}
    llama: dict[int, dict[str, Tensor]] = {}
    for tensor in info.tensors:
        micro_match = MICROGPT_PATTERN.fullmatch(tensor.name)
        if micro_match:
            role = {
                "wq": "q",
                "wk": "k",
                "wv": "v",
                "wo": "o",
            }[micro_match.group(2)]
            microgpt.setdefault(int(micro_match.group(1)), {})[role] = tensor
            continue
        llama_match = LLAMA_PATTERN.fullmatch(tensor.name)
        if llama_match:
            role = llama_match.group(2).split("_", 1)[0]
            llama.setdefault(int(llama_match.group(1)), {})[role] = tensor

    if microgpt and llama:
        raise SpikeError(f"{info.path}: mixed MicroGPT and Llama attention naming")
    if not microgpt and not llama:
        raise SpikeError(f"{info.path}: no recognized attention tensors")

    family = "microgpt" if microgpt else "llama"
    by_layer = microgpt if microgpt else llama
    expected_layers = set(range(config.num_layers))
    if set(by_layer) != expected_layers:
        raise SpikeError(
            f"{info.path}: attention layers {sorted(by_layer)} do not match "
            f"declared layers {sorted(expected_layers)}"
        )

    required = {"q", "k", "v", "o"}
    plans: list[AttentionPlan] = []
    for layer, tensors in sorted(by_layer.items()):
        if set(tensors) != required:
            raise SpikeError(
                f"{info.path}: layer {layer} has incomplete attention tensor "
                f"set {sorted(tensors)}"
            )
        q_tensor = tensors["q"]
        k_tensor = tensors["k"]
        v_tensor = tensors["v"]
        o_tensor = tensors["o"]
        for tensor in (q_tensor, k_tensor, v_tensor, o_tensor):
            _require_matrix(tensor)
        expected = {
            q_tensor.name: (config.hidden_dim, config.hidden_dim),
            k_tensor.name: (config.kv_dim, config.hidden_dim),
            v_tensor.name: (config.kv_dim, config.hidden_dim),
            o_tensor.name: (config.hidden_dim, config.hidden_dim),
        }
        for tensor in (q_tensor, k_tensor, v_tensor, o_tensor):
            if (tensor.shape0, tensor.shape1) != expected[tensor.name]:
                raise SpikeError(
                    f"{info.path}: {tensor.name} has shape "
                    f"[{tensor.shape0}, {tensor.shape1}], expected "
                    f"{list(expected[tensor.name])}"
                )
        plans.append(
            AttentionPlan(
                family,
                layer,
                config,
                q_tensor,
                k_tensor,
                v_tensor,
                o_tensor,
            )
        )
    return tuple(plans)


def _derived_map(
    base_key: bytes,
    plan: AttentionPlan,
    role: bytes,
    size: int,
    group: int = -1,
):
    domain = (
        b"int-llm-attention-head-permutation-v1\0"
        + plan.family.encode("ascii")
        + b"\0"
        + plan.layer.to_bytes(4, "little")
        + plan.config.num_heads.to_bytes(4, "little")
        + plan.config.num_kv_heads.to_bytes(4, "little")
        + plan.config.head_dim.to_bytes(4, "little")
        + role
        + group.to_bytes(4, "little", signed=True)
    )
    derived_key = hmac.new(base_key, domain, hashlib.sha256).digest()
    return generate_map(size, derived_key)


def derive_head_maps(base_key: bytes, plan: AttentionPlan) -> HeadMaps:
    if not base_key:
        raise SpikeError("key file is empty")
    config = plan.config
    kv_old_to_new = (
        (0,)
        if config.num_kv_heads == 1
        else _derived_map(
            base_key,
            plan,
            b"kv-groups\0",
            config.num_kv_heads,
        ).old_to_new
    )
    q_old_to_new = [-1] * config.num_heads
    for old_kv in range(config.num_kv_heads):
        local_old_to_new = (
            (0,)
            if config.gqa_group == 1
            else _derived_map(
                base_key,
                plan,
                b"q-within-kv-group\0",
                config.gqa_group,
                old_kv,
            ).old_to_new
        )
        new_kv = kv_old_to_new[old_kv]
        for old_local in range(config.gqa_group):
            old_q = old_kv * config.gqa_group + old_local
            new_local = local_old_to_new[old_local]
            new_q = new_kv * config.gqa_group + new_local
            q_old_to_new[old_q] = new_q
    if sorted(q_old_to_new) != list(range(config.num_heads)):
        raise AssertionError("derived Q-head map is not bijective")
    return HeadMaps(tuple(q_old_to_new), kv_old_to_new)


def invert_permutation(old_to_new: tuple[int, ...]) -> tuple[int, ...]:
    new_to_old = [-1] * len(old_to_new)
    for old, new in enumerate(old_to_new):
        new_to_old[new] = old
    if any(value < 0 for value in new_to_old):
        raise AssertionError("permutation is incomplete")
    return tuple(new_to_old)


def expanded_source_indices(
    old_to_new: tuple[int, ...],
    head_dim: int,
    inverse: bool,
) -> tuple[int, ...]:
    """Return a source coordinate for every destination coordinate."""
    destination_to_source = (
        old_to_new if inverse else invert_permutation(old_to_new)
    )
    return tuple(
        source_head * head_dim + coordinate
        for source_head in destination_to_source
        for coordinate in range(head_dim)
    )


def _numpy_matrix(path: Path, tensor: Tensor, mode: str):
    if np is None:
        raise AssertionError("NumPy is unavailable")
    return np.memmap(
        path,
        dtype=np.dtype("<i8"),
        mode=mode,
        offset=tensor.data_offset,
        shape=(tensor.shape0, tensor.shape1),
        order="C",
    )


def _chunk_rows(tensor: Tensor) -> int:
    return max(1, COPY_CHUNK // (tensor.shape1 * 8))


def _permute_rows_numpy(
    source: Path,
    destination: Path,
    tensor: Tensor,
    indices: tuple[int, ...],
) -> None:
    src = _numpy_matrix(source, tensor, "r")
    dst = _numpy_matrix(destination, tensor, "r+")
    index_array = np.asarray(indices, dtype=np.intp)
    chunk_rows = _chunk_rows(tensor)
    for begin in range(0, tensor.shape0, chunk_rows):
        end = min(begin + chunk_rows, tensor.shape0)
        dst[begin:end, :] = src[index_array[begin:end], :]
    dst.flush()
    del dst
    del src


def _permute_columns_numpy(
    source: Path,
    destination: Path,
    tensor: Tensor,
    indices: tuple[int, ...],
) -> None:
    src = _numpy_matrix(source, tensor, "r")
    dst = _numpy_matrix(destination, tensor, "r+")
    index_array = np.asarray(indices, dtype=np.intp)
    chunk_rows = _chunk_rows(tensor)
    for begin in range(0, tensor.shape0, chunk_rows):
        end = min(begin + chunk_rows, tensor.shape0)
        dst[begin:end, :] = src[begin:end, :][:, index_array]
    dst.flush()
    del dst
    del src


def _permute_rows_python(
    source_fd: int,
    destination_fd: int,
    tensor: Tensor,
    indices: tuple[int, ...],
) -> None:
    row_bytes = tensor.shape1 * 8
    for destination_row, source_row in enumerate(indices):
        data = os.pread(
            source_fd,
            row_bytes,
            tensor.data_offset + source_row * row_bytes,
        )
        if len(data) != row_bytes:
            raise SpikeError(f"short row read in {tensor.name}")
        pwrite_all(
            destination_fd,
            data,
            tensor.data_offset + destination_row * row_bytes,
        )


def _permute_columns_python(
    source_fd: int,
    destination_fd: int,
    tensor: Tensor,
    indices: tuple[int, ...],
) -> None:
    row_bytes = tensor.shape1 * 8
    for row in range(tensor.shape0):
        source_row = os.pread(
            source_fd,
            row_bytes,
            tensor.data_offset + row * row_bytes,
        )
        if len(source_row) != row_bytes:
            raise SpikeError(f"short row read in {tensor.name}")
        destination_row = bytearray(row_bytes)
        for destination_column, source_column in enumerate(indices):
            source_start = source_column * 8
            destination_start = destination_column * 8
            destination_row[destination_start : destination_start + 8] = (
                source_row[source_start : source_start + 8]
            )
        pwrite_all(
            destination_fd,
            destination_row,
            tensor.data_offset + row * row_bytes,
        )


def transform_tensor(
    source: Path,
    destination: Path,
    source_fd: int,
    destination_fd: int,
    tensor: Tensor,
    indices: tuple[int, ...],
    *,
    columns: bool,
) -> None:
    started = time.monotonic()
    if np is not None:
        if columns:
            _permute_columns_numpy(source, destination, tensor, indices)
        else:
            _permute_rows_numpy(source, destination, tensor, indices)
        engine = "numpy"
    else:
        if columns:
            _permute_columns_python(
                source_fd, destination_fd, tensor, indices
            )
        else:
            _permute_rows_python(source_fd, destination_fd, tensor, indices)
        engine = "python"
    elapsed = time.monotonic() - started
    rate = tensor.byte_size / max(elapsed, 1e-9) / (1024**2)
    axis = "columns" if columns else "rows"
    print(
        f"  {tensor.name}: {axis}, {tensor.byte_size:,} bytes in "
        f"{elapsed:.2f}s ({rate:.1f} MiB/s, {engine})"
    )


def convert_attention(
    source: Path,
    destination: Path,
    key_path: Path,
    *,
    inverse: bool = False,
) -> None:
    info = parse_mgw(source)
    config = read_attention_config(source)
    plans = discover_attention_plans(info, config)
    base_key = key_path.read_bytes()
    if not base_key:
        raise SpikeError("key file is empty")
    if destination.exists():
        raise SpikeError(f"refusing to overwrite existing output: {destination}")
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists():
        raise SpikeError(
            f"partial output already exists: {partial}; inspect/remove it explicitly"
        )
    if source.resolve() == destination.resolve():
        raise SpikeError("source and destination must differ")

    print(f"source:       {source}")
    print(f"destination:  {destination}")
    print(f"model bytes:  {info.size:,}")
    print(f"architecture: {plans[0].family}")
    print(f"layers:       {len(plans)}")
    print(
        f"heads:        {config.num_heads} Q / {config.num_kv_heads} KV "
        f"(group {config.gqa_group}, dim {config.head_dim})"
    )
    print(f"operation:    {'restore heads' if inverse else 'permute heads'}")
    print(f"key id:       {hashlib.sha256(base_key).hexdigest()[:32]}")

    try:
        copy_file(source, partial)
        source_fd = -1
        destination_fd = -1
        try:
            source_fd = os.open(source, os.O_RDONLY)
            destination_fd = os.open(partial, os.O_RDWR)
            for plan in plans:
                maps = derive_head_maps(base_key, plan)
                q_indices = expanded_source_indices(
                    maps.q_old_to_new, config.head_dim, inverse
                )
                kv_indices = expanded_source_indices(
                    maps.kv_old_to_new, config.head_dim, inverse
                )
                moved_q = sum(
                    old != new
                    for old, new in enumerate(maps.q_old_to_new)
                )
                moved_kv = sum(
                    old != new
                    for old, new in enumerate(maps.kv_old_to_new)
                )
                print(
                    f"layer {plan.layer}: Q {moved_q}/{config.num_heads}, "
                    f"KV {moved_kv}/{config.num_kv_heads} heads moved"
                )
                for tensor, indices, columns in (
                    (plan.q_tensor, q_indices, False),
                    (plan.k_tensor, kv_indices, False),
                    (plan.v_tensor, kv_indices, False),
                    (plan.o_tensor, q_indices, True),
                ):
                    transform_tensor(
                        source,
                        partial,
                        source_fd,
                        destination_fd,
                        tensor,
                        indices,
                        columns=columns,
                    )
            os.fsync(destination_fd)
        finally:
            if destination_fd >= 0:
                os.close(destination_fd)
            if source_fd >= 0:
                os.close(source_fd)
        os.replace(partial, destination)
    except BaseException:
        print(
            f"conversion did not complete; partial file retained at {partial}",
            file=sys.stderr,
        )
        raise
    print(f"complete: {destination}")


def _verify_rows(
    source: Path,
    destination: Path,
    source_fd: int,
    destination_fd: int,
    tensor: Tensor,
    indices: tuple[int, ...],
) -> None:
    if np is not None:
        src = _numpy_matrix(source, tensor, "r")
        dst = _numpy_matrix(destination, tensor, "r")
        index_array = np.asarray(indices, dtype=np.intp)
        chunk_rows = _chunk_rows(tensor)
        for begin in range(0, tensor.shape0, chunk_rows):
            end = min(begin + chunk_rows, tensor.shape0)
            if not np.array_equal(
                dst[begin:end, :], src[index_array[begin:end], :]
            ):
                raise SpikeError(
                    f"{tensor.name}: prescribed head-row permutation differs"
                )
        del dst
        del src
        return

    row_bytes = tensor.shape1 * 8
    for destination_row, source_row in enumerate(indices):
        expected = os.pread(
            source_fd,
            row_bytes,
            tensor.data_offset + source_row * row_bytes,
        )
        actual = os.pread(
            destination_fd,
            row_bytes,
            tensor.data_offset + destination_row * row_bytes,
        )
        if expected != actual:
            raise SpikeError(
                f"{tensor.name}: row mismatch source={source_row}, "
                f"destination={destination_row}"
            )


def _verify_columns(
    source: Path,
    destination: Path,
    source_fd: int,
    destination_fd: int,
    tensor: Tensor,
    indices: tuple[int, ...],
) -> None:
    if np is not None:
        src = _numpy_matrix(source, tensor, "r")
        dst = _numpy_matrix(destination, tensor, "r")
        index_array = np.asarray(indices, dtype=np.intp)
        chunk_rows = _chunk_rows(tensor)
        for begin in range(0, tensor.shape0, chunk_rows):
            end = min(begin + chunk_rows, tensor.shape0)
            if not np.array_equal(
                dst[begin:end, :], src[begin:end, :][:, index_array]
            ):
                raise SpikeError(
                    f"{tensor.name}: prescribed head-column permutation differs"
                )
        del dst
        del src
        return

    row_bytes = tensor.shape1 * 8
    for row in range(tensor.shape0):
        source_row = os.pread(
            source_fd, row_bytes, tensor.data_offset + row * row_bytes
        )
        destination_row = os.pread(
            destination_fd,
            row_bytes,
            tensor.data_offset + row * row_bytes,
        )
        if len(source_row) != row_bytes or len(destination_row) != row_bytes:
            raise SpikeError(f"short verification read in {tensor.name}")
        for destination_column, source_column in enumerate(indices):
            source_start = source_column * 8
            destination_start = destination_column * 8
            if (
                source_row[source_start : source_start + 8]
                != destination_row[destination_start : destination_start + 8]
            ):
                raise SpikeError(
                    f"{tensor.name}: column mismatch row={row}, "
                    f"source={source_column}, destination={destination_column}"
                )


def verify_attention(
    source: Path,
    destination: Path,
    key_path: Path,
) -> None:
    source_info = parse_mgw(source)
    destination_info = parse_mgw(destination)
    if source_info.size != destination_info.size:
        raise SpikeError("source/destination size mismatch")
    if source_info.tensors != destination_info.tensors:
        raise SpikeError("source/destination tensor indexes differ")
    source_config = read_attention_config(source)
    if source_config != read_attention_config(destination):
        raise SpikeError("source/destination attention configs differ")
    plans = discover_attention_plans(source_info, source_config)
    base_key = key_path.read_bytes()
    if not base_key:
        raise SpikeError("key file is empty")

    source_fd = os.open(source, os.O_RDONLY)
    destination_fd = os.open(destination, os.O_RDONLY)
    try:
        for plan in plans:
            maps = derive_head_maps(base_key, plan)
            q_indices = expanded_source_indices(
                maps.q_old_to_new, source_config.head_dim, False
            )
            kv_indices = expanded_source_indices(
                maps.kv_old_to_new, source_config.head_dim, False
            )
            for tensor, indices in (
                (plan.q_tensor, q_indices),
                (plan.k_tensor, kv_indices),
                (plan.v_tensor, kv_indices),
            ):
                _verify_rows(
                    source,
                    destination,
                    source_fd,
                    destination_fd,
                    tensor,
                    indices,
                )
                print(
                    f"PASS head rows: {tensor.name} "
                    f"({tensor.shape0 // source_config.head_dim:,} heads)"
                )
            _verify_columns(
                source,
                destination,
                source_fd,
                destination_fd,
                plan.o_tensor,
                q_indices,
            )
            print(
                f"PASS head columns: {plan.o_tensor.name} "
                f"({source_config.num_heads:,} heads)"
            )

        transformed = [
            tensor
            for plan in plans
            for tensor in plan.tensors
        ]
        unchanged_spans = complement_spans(
            source_info.size,
            ((tensor.data_offset, tensor.byte_size) for tensor in transformed),
        )
        source_hash, destination_hash = hash_equal_regions(
            source_fd, destination_fd, unchanged_spans
        )
        if source_hash != destination_hash:
            raise SpikeError("bytes outside transformed attention tensors differ")
        print(f"PASS unchanged bytes: sha256 {source_hash}")
    finally:
        os.close(destination_fd)
        os.close(source_fd)


def print_inspection(info: MgwInfo) -> None:
    config = read_attention_config(info.path)
    plans = discover_attention_plans(info, config)
    total_bytes = sum(
        tensor.byte_size for plan in plans for tensor in plan.tensors
    )
    print(f"path:              {info.path}")
    print(f"model bytes:       {info.size:,}")
    print(f"architecture:      {plans[0].family}")
    print(f"attention layers:  {len(plans)}")
    print(f"Q heads:           {config.num_heads:,}")
    print(f"KV heads:          {config.num_kv_heads:,}")
    print(f"Q per KV group:    {config.gqa_group:,}")
    print(f"head dimension:    {config.head_dim:,}")
    print(f"transformed bytes: {total_bytes:,}")
    for plan in plans:
        print(f"  layer {plan.layer}:")
        for tensor in (plan.q_tensor, plan.k_tensor, plan.v_tensor):
            print(
                f"    head rows:    {tensor.name} "
                f"[{tensor.shape0}, {tensor.shape1}]"
            )
        tensor = plan.o_tensor
        print(
            f"    head columns: {tensor.name} "
            f"[{tensor.shape0}, {tensor.shape1}]"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect = subparsers.add_parser(
        "inspect", help="inspect recognized attention tensors"
    )
    inspect.add_argument("mgw", type=Path)

    convert = subparsers.add_parser(
        "convert", help="permute coordinated attention-head blocks"
    )
    convert.add_argument("--input", type=Path, required=True)
    convert.add_argument("--output", type=Path, required=True)
    convert.add_argument("--key-file", type=Path, required=True)
    convert.add_argument(
        "--inverse", action="store_true", help="restore original head order"
    )

    verify = subparsers.add_parser(
        "verify", help="verify transformed attention tensors and unchanged bytes"
    )
    verify.add_argument("--input", type=Path, required=True)
    verify.add_argument("--output", type=Path, required=True)
    verify.add_argument("--key-file", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "inspect":
        print_inspection(parse_mgw(args.mgw))
    elif args.command == "convert":
        convert_attention(
            args.input,
            args.output,
            args.key_file,
            inverse=args.inverse,
        )
    elif args.command == "verify":
        verify_attention(args.input, args.output, args.key_file)
    else:
        raise AssertionError(args.command)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, SpikeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
