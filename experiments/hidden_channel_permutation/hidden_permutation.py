#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

"""Exact global residual-stream basis permutations for MGW checkpoints.

The same hidden-coordinate permutation is used throughout the residual stream.
Embeddings and learned norm vectors move into the new basis.  Linear maps that
consume residual vectors receive compensated input-column permutations; maps
that produce residual vectors receive output-row permutations.  Q/K/V output
coordinates remain canonical, so RoPE coordinates are not changed.

All stored values remain int64_t Q16.48 bytes; this tool performs no arithmetic
on them.  This is an exploratory equivalent-layout transformation, not an
encryption mechanism.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.attention_head_permutation import (  # noqa: E402
    attention_permutation as matrix_io,
)
from token_permutation import (  # noqa: E402
    COPY_CHUNK,
    MgwInfo,
    SpikeError,
    Tensor,
    TokenMap,
    complement_spans,
    copy_file,
    generate_map,
    hash_equal_regions,
    parse_mgw,
    pwrite_all,
)


MICRO_LAYER_PATTERN = re.compile(
    r"^layers\.(\d+)\."
    r"(attn_wq|attn_wk|attn_wv|attn_wo|mlp_fc1|mlp_fc2)$"
)
LLAMA_LAYER_PATTERN = re.compile(
    r"^model\.layers\.(\d+)\."
    r"(input_layernorm\.weight|post_attention_layernorm\.weight|"
    r"self_attn\.(?:q_proj|k_proj|v_proj|o_proj)\.weight|"
    r"mlp\.(?:gate_proj|up_proj|down_proj)\.weight)$"
)
HIDDEN_ORDER_FORMAT = "int-llm-hidden-order-v1"
HIDDEN_ORDER_DOMAIN = b"int-llm-explicit-hidden-order-v1\0"


@dataclass(frozen=True)
class HiddenPlan:
    family: str
    hidden_dim: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    column_tensors: tuple[Tensor, ...]
    row_tensors: tuple[Tensor, ...]
    vector_tensors: tuple[Tensor, ...]

    @property
    def tensors(self) -> tuple[Tensor, ...]:
        return self.column_tensors + self.row_tensors + self.vector_tensors


def _matrix(tensor: Tensor, *, rows: int | None, columns: int | None) -> None:
    if tensor.ndims != 2 or tensor.shape0 <= 0 or tensor.shape1 <= 0:
        raise SpikeError(f"{tensor.name!r} is not a non-empty matrix")
    if rows is not None and tensor.shape0 != rows:
        raise SpikeError(
            f"{tensor.name!r} has {tensor.shape0} rows; expected {rows}"
        )
    if columns is not None and tensor.shape1 != columns:
        raise SpikeError(
            f"{tensor.name!r} has {tensor.shape1} columns; expected {columns}"
        )


def _vector(tensor: Tensor, size: int) -> None:
    if tensor.ndims != 1 or tensor.shape0 != size or tensor.shape1 != 0:
        raise SpikeError(
            f"{tensor.name!r} is not a [{size}] vector"
        )


def discover_hidden_plan(info: MgwInfo) -> HiddenPlan:
    config = matrix_io.read_attention_config(info.path)
    by_name = {tensor.name: tensor for tensor in info.tensors}
    family = (
        "microgpt"
        if "wte" in by_name
        else "llama"
        if "model.embed_tokens.weight" in by_name
        else ""
    )
    if not family:
        raise SpikeError(f"{info.path}: unsupported hidden-basis tensor naming")

    column_names: list[str] = []
    row_names: list[str] = []
    vector_names: list[str] = []
    allowed_auxiliary: set[str] = set()

    if family == "microgpt":
        column_names.extend(("wte", "wpe", "lm_head"))
        for layer in range(config.num_layers):
            prefix = f"layers.{layer}"
            column_names.extend(
                (
                    f"{prefix}.attn_wq",
                    f"{prefix}.attn_wk",
                    f"{prefix}.attn_wv",
                    f"{prefix}.mlp_fc1",
                )
            )
            row_names.extend(
                (f"{prefix}.attn_wo", f"{prefix}.mlp_fc2")
            )
        allowed_auxiliary = {"tokenizer.uchars", "rng.state"}
    else:
        column_names.append("model.embed_tokens.weight")
        if "lm_head.weight" in by_name:
            column_names.append("lm_head.weight")
        elif not info.lm_head_tied:
            raise SpikeError(f"{info.path}: untied lm_head.weight is missing")
        vector_names.append("model.norm.weight")
        for layer in range(config.num_layers):
            prefix = f"model.layers.{layer}"
            column_names.extend(
                (
                    f"{prefix}.self_attn.q_proj.weight",
                    f"{prefix}.self_attn.k_proj.weight",
                    f"{prefix}.self_attn.v_proj.weight",
                    f"{prefix}.mlp.gate_proj.weight",
                    f"{prefix}.mlp.up_proj.weight",
                )
            )
            row_names.extend(
                (
                    f"{prefix}.self_attn.o_proj.weight",
                    f"{prefix}.mlp.down_proj.weight",
                )
            )
            vector_names.extend(
                (
                    f"{prefix}.input_layernorm.weight",
                    f"{prefix}.post_attention_layernorm.weight",
                )
            )

    expected = set(column_names) | set(row_names) | set(vector_names)
    missing = expected - set(by_name)
    if missing:
        raise SpikeError(
            f"{info.path}: missing hidden-basis tensors {sorted(missing)}"
        )
    unexpected = set(by_name) - expected - allowed_auxiliary
    if unexpected:
        raise SpikeError(
            f"{info.path}: unclassified tensors prevent an all-weight claim: "
            f"{sorted(unexpected)}"
        )

    columns = tuple(by_name[name] for name in column_names)
    rows = tuple(by_name[name] for name in row_names)
    vectors = tuple(by_name[name] for name in vector_names)
    for tensor in columns:
        _matrix(tensor, rows=None, columns=config.hidden_dim)
    for tensor in rows:
        _matrix(tensor, rows=config.hidden_dim, columns=None)
    for tensor in vectors:
        _vector(tensor, config.hidden_dim)

    return HiddenPlan(
        family,
        config.hidden_dim,
        config.num_layers,
        config.num_heads,
        config.num_kv_heads,
        config.head_dim,
        columns,
        rows,
        vectors,
    )


def derive_hidden_map(base_key: bytes, plan: HiddenPlan):
    if not base_key:
        raise SpikeError("key file is empty")
    domain = (
        b"int-llm-residual-hidden-channel-permutation-v1\0"
        + plan.family.encode("ascii")
        + b"\0"
        + plan.hidden_dim.to_bytes(4, "little")
        + plan.num_layers.to_bytes(4, "little")
        + plan.num_heads.to_bytes(4, "little")
        + plan.num_kv_heads.to_bytes(4, "little")
        + plan.head_dim.to_bytes(4, "little")
    )
    derived_key = hmac.new(base_key, domain, hashlib.sha256).digest()
    return generate_map(plan.hidden_dim, derived_key)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        while chunk := file_obj.read(COPY_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def load_explicit_hidden_map(
    path: Path,
    plan: HiddenPlan,
    *,
    source: Path | None = None,
    require_source_hash: bool = True,
) -> TokenMap:
    """Load one complete, source-bound residual-coordinate order.

    ``new_to_old[j]`` names the original residual coordinate stored at physical
    position ``j``. The optional metadata object is retained for layout tools
    but deliberately ignored by this converter.
    """

    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SpikeError(f"{path}: invalid UTF-8 JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise SpikeError(f"{path}: top-level JSON value must be an object")

    required = {
        "format",
        "source_sha256",
        "family",
        "hidden_dim",
        "new_to_old",
    }
    allowed = required | {"metadata"}
    fields = set(document)
    missing = sorted(required - fields)
    unexpected = sorted(fields - allowed)
    if missing or unexpected:
        details: list[str] = []
        if missing:
            details.append(f"missing fields {missing}")
        if unexpected:
            details.append(f"unexpected fields {unexpected}")
        raise SpikeError(f"{path}: " + "; ".join(details))
    if document["format"] != HIDDEN_ORDER_FORMAT:
        raise SpikeError(
            f"{path}: unsupported format {document['format']!r}; "
            f"expected {HIDDEN_ORDER_FORMAT!r}"
        )

    source_sha256 = document["source_sha256"]
    if not isinstance(source_sha256, str) or not re.fullmatch(
        r"[0-9a-f]{64}", source_sha256
    ):
        raise SpikeError(f"{path}: source_sha256 must be 64 lowercase hex digits")
    if require_source_hash:
        if source is None:
            raise AssertionError("source is required when checking source_sha256")
        actual_sha256 = _sha256_file(source)
        if actual_sha256 != source_sha256:
            raise SpikeError(
                f"{path}: source SHA-256 mismatch: expected {source_sha256}, "
                f"got {actual_sha256}"
            )
    if document["family"] != plan.family:
        raise SpikeError(f"{path}: family differs from checkpoint")
    if document["hidden_dim"] != plan.hidden_dim:
        raise SpikeError(f"{path}: hidden_dim differs from checkpoint")
    if "metadata" in document and not isinstance(document["metadata"], dict):
        raise SpikeError(f"{path}: metadata must be a JSON object")

    values = document["new_to_old"]
    if not isinstance(values, list) or len(values) != plan.hidden_dim:
        actual = len(values) if isinstance(values, list) else "non-array"
        raise SpikeError(
            f"{path}: new_to_old length {actual} != {plan.hidden_dim}"
        )
    seen = bytearray(plan.hidden_dim)
    new_to_old: list[int] = []
    for new_id, old_id in enumerate(values):
        if type(old_id) is not int:
            raise SpikeError(f"{path}: new_to_old[{new_id}] must be an integer")
        if old_id < 0 or old_id >= plan.hidden_dim:
            raise SpikeError(
                f"{path}: new_to_old[{new_id}]={old_id} outside "
                f"[0, {plan.hidden_dim})"
            )
        if seen[old_id]:
            raise SpikeError(f"{path}: duplicates original coordinate {old_id}")
        seen[old_id] = 1
        new_to_old.append(old_id)

    old_to_new = [0] * plan.hidden_dim
    for new_id, old_id in enumerate(new_to_old):
        old_to_new[old_id] = new_id
    family = plan.family.encode("ascii")
    canonical = (
        struct.pack("<II", plan.hidden_dim, len(family))
        + family
        + struct.pack(f"<{plan.hidden_dim}I", *new_to_old)
    )
    order_id = hashlib.sha256(HIDDEN_ORDER_DOMAIN + canonical).digest()[:16]
    return TokenMap(
        vocab_size=plan.hidden_dim,
        key_id=order_id,
        old_to_new=tuple(old_to_new),
        new_to_old=tuple(new_to_old),
    )


def resolve_hidden_map(
    plan: HiddenPlan,
    source: Path,
    *,
    key_path: Path | None,
    permutation_path: Path | None,
    inverse: bool,
) -> tuple[TokenMap, str]:
    if (key_path is None) == (permutation_path is None):
        raise SpikeError("provide exactly one of key_path or permutation_path")
    if permutation_path is not None:
        hidden_map = load_explicit_hidden_map(
            permutation_path,
            plan,
            source=source,
            require_source_hash=not inverse,
        )
        return hidden_map, f"explicit order {permutation_path}"

    assert key_path is not None
    base_key = key_path.read_bytes()
    if not base_key:
        raise SpikeError("key file is empty")
    return (
        derive_hidden_map(base_key, plan),
        f"key {hashlib.sha256(base_key).hexdigest()[:32]}",
    )


def source_indices(hidden_map, inverse: bool) -> tuple[int, ...]:
    return hidden_map.old_to_new if inverse else hidden_map.new_to_old


def transform_vector(
    source_fd: int,
    destination_fd: int,
    tensor: Tensor,
    indices: tuple[int, ...],
) -> None:
    started = time.monotonic()
    source_data = os.pread(source_fd, tensor.byte_size, tensor.data_offset)
    if len(source_data) != tensor.byte_size:
        raise SpikeError(f"short vector read in {tensor.name}")
    destination_data = bytearray(tensor.byte_size)
    for destination_index, source_index in enumerate(indices):
        source_begin = source_index * 8
        destination_begin = destination_index * 8
        destination_data[destination_begin : destination_begin + 8] = (
            source_data[source_begin : source_begin + 8]
        )
    pwrite_all(destination_fd, destination_data, tensor.data_offset)
    elapsed = time.monotonic() - started
    rate = tensor.byte_size / max(elapsed, 1e-9) / (1024**2)
    print(
        f"  {tensor.name}: vector, {tensor.byte_size:,} bytes in "
        f"{elapsed:.2f}s ({rate:.1f} MiB/s)"
    )


def convert_hidden(
    source: Path,
    destination: Path,
    key_path: Path | None = None,
    *,
    permutation_path: Path | None = None,
    inverse: bool = False,
) -> None:
    info = parse_mgw(source)
    plan = discover_hidden_plan(info)
    hidden_map, map_description = resolve_hidden_map(
        plan,
        source,
        key_path=key_path,
        permutation_path=permutation_path,
        inverse=inverse,
    )
    indices = source_indices(hidden_map, inverse)

    if destination.exists():
        raise SpikeError(f"refusing to overwrite existing output: {destination}")
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists():
        raise SpikeError(
            f"partial output already exists: {partial}; inspect/remove it explicitly"
        )
    if source.resolve() == destination.resolve():
        raise SpikeError("source and destination must differ")

    moved = sum(
        old != new for old, new in enumerate(hidden_map.old_to_new)
    )
    print(f"source:       {source}")
    print(f"destination:  {destination}")
    print(f"model bytes:  {info.size:,}")
    print(f"architecture: {plan.family}")
    print(f"layers:       {plan.num_layers}")
    print(f"hidden:       {moved}/{plan.hidden_dim} coordinates moved")
    print(
        f"operation:    "
        f"{'restore residual basis' if inverse else 'permute residual basis'}"
    )
    print(f"map source:   {map_description}")

    try:
        copy_file(source, partial)
        source_fd = -1
        destination_fd = -1
        try:
            source_fd = os.open(source, os.O_RDONLY)
            destination_fd = os.open(partial, os.O_RDWR)
            for tensor in plan.column_tensors:
                matrix_io.transform_tensor(
                    source,
                    partial,
                    source_fd,
                    destination_fd,
                    tensor,
                    indices,
                    columns=True,
                )
            for tensor in plan.row_tensors:
                matrix_io.transform_tensor(
                    source,
                    partial,
                    source_fd,
                    destination_fd,
                    tensor,
                    indices,
                    columns=False,
                )
            for tensor in plan.vector_tensors:
                transform_vector(
                    source_fd,
                    destination_fd,
                    tensor,
                    indices,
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


def verify_vector(
    source_fd: int,
    destination_fd: int,
    tensor: Tensor,
    indices: tuple[int, ...],
) -> None:
    source_data = os.pread(source_fd, tensor.byte_size, tensor.data_offset)
    destination_data = os.pread(
        destination_fd, tensor.byte_size, tensor.data_offset
    )
    if len(source_data) != tensor.byte_size or len(destination_data) != tensor.byte_size:
        raise SpikeError(f"short vector verification read in {tensor.name}")
    for destination_index, source_index in enumerate(indices):
        source_begin = source_index * 8
        destination_begin = destination_index * 8
        if (
            source_data[source_begin : source_begin + 8]
            != destination_data[destination_begin : destination_begin + 8]
        ):
            raise SpikeError(
                f"{tensor.name}: vector mismatch source={source_index}, "
                f"destination={destination_index}"
            )


def verify_hidden(
    source: Path,
    destination: Path,
    key_path: Path | None = None,
    *,
    permutation_path: Path | None = None,
) -> None:
    source_info = parse_mgw(source)
    destination_info = parse_mgw(destination)
    if source_info.size != destination_info.size:
        raise SpikeError("source/destination size mismatch")
    if source_info.tensors != destination_info.tensors:
        raise SpikeError("source/destination tensor indexes differ")
    if (
        matrix_io.read_attention_config(source)
        != matrix_io.read_attention_config(destination)
    ):
        raise SpikeError("source/destination model configs differ")
    plan = discover_hidden_plan(source_info)
    hidden_map, _map_description = resolve_hidden_map(
        plan,
        source,
        key_path=key_path,
        permutation_path=permutation_path,
        inverse=False,
    )
    indices = source_indices(hidden_map, False)

    source_fd = os.open(source, os.O_RDONLY)
    destination_fd = os.open(destination, os.O_RDONLY)
    try:
        for tensor in plan.column_tensors:
            matrix_io._verify_columns(
                source,
                destination,
                source_fd,
                destination_fd,
                tensor,
                indices,
            )
            print(f"PASS residual input columns: {tensor.name}")
        for tensor in plan.row_tensors:
            matrix_io._verify_rows(
                source,
                destination,
                source_fd,
                destination_fd,
                tensor,
                indices,
            )
            print(f"PASS residual output rows: {tensor.name}")
        for tensor in plan.vector_tensors:
            verify_vector(
                source_fd,
                destination_fd,
                tensor,
                indices,
            )
            print(f"PASS residual vector: {tensor.name}")

        unchanged_spans = complement_spans(
            source_info.size,
            ((tensor.data_offset, tensor.byte_size) for tensor in plan.tensors),
        )
        source_hash, destination_hash = hash_equal_regions(
            source_fd, destination_fd, unchanged_spans
        )
        if source_hash != destination_hash:
            raise SpikeError("bytes outside hidden-basis weight tensors differ")
        print(f"PASS unchanged bytes: sha256 {source_hash}")
    finally:
        os.close(destination_fd)
        os.close(source_fd)


def print_inspection(info: MgwInfo) -> None:
    plan = discover_hidden_plan(info)
    total_bytes = sum(tensor.byte_size for tensor in plan.tensors)
    print(f"path:                 {info.path}")
    print(f"model bytes:          {info.size:,}")
    print(f"architecture:         {plan.family}")
    print(f"layers:               {plan.num_layers}")
    print(f"hidden dimension:     {plan.hidden_dim:,}")
    print(f"input-column tensors: {len(plan.column_tensors):,}")
    print(f"output-row tensors:   {len(plan.row_tensors):,}")
    print(f"norm/vector tensors:  {len(plan.vector_tensors):,}")
    print(f"weight tensors:       {len(plan.tensors):,}")
    print(f"weight bytes:         {total_bytes:,}")
    print(f"non-weight bytes:     {info.size - total_bytes:,}")
    for label, tensors in (
        ("input columns", plan.column_tensors),
        ("output rows", plan.row_tensors),
        ("vector entries", plan.vector_tensors),
    ):
        print(f"{label}:")
        for tensor in tensors:
            shape = (
                f"[{tensor.shape0}]"
                if tensor.ndims == 1
                else f"[{tensor.shape0}, {tensor.shape1}]"
            )
            print(f"  {tensor.name} {shape}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect = subparsers.add_parser(
        "inspect", help="inspect residual-basis tensor axes"
    )
    inspect.add_argument("mgw", type=Path)

    convert = subparsers.add_parser(
        "convert", help="permute the global residual hidden basis"
    )
    convert.add_argument("--input", type=Path, required=True)
    convert.add_argument("--output", type=Path, required=True)
    convert_map = convert.add_mutually_exclusive_group(required=True)
    convert_map.add_argument("--key-file", type=Path)
    convert_map.add_argument(
        "--permutation-file",
        type=Path,
        help="explicit int-llm-hidden-order-v1 JSON file",
    )
    convert.add_argument(
        "--inverse", action="store_true", help="restore the original basis"
    )

    verify = subparsers.add_parser(
        "verify", help="verify all transformed axes and unchanged bytes"
    )
    verify.add_argument("--input", type=Path, required=True)
    verify.add_argument("--output", type=Path, required=True)
    verify_map = verify.add_mutually_exclusive_group(required=True)
    verify_map.add_argument("--key-file", type=Path)
    verify_map.add_argument(
        "--permutation-file",
        type=Path,
        help="explicit int-llm-hidden-order-v1 JSON file",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "inspect":
        print_inspection(parse_mgw(args.mgw))
    elif args.command == "convert":
        convert_hidden(
            args.input,
            args.output,
            args.key_file,
            permutation_path=args.permutation_file,
            inverse=args.inverse,
        )
    elif args.command == "verify":
        verify_hidden(
            args.input,
            args.output,
            args.key_file,
            permutation_path=args.permutation_file,
        )
    else:
        raise AssertionError(args.command)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, SpikeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
