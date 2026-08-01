#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

"""Byte-exact vocabulary-row permutations for single-file safetensors.

The tensor payload is never decoded as floating point. Complete rows are copied
in their stored dtype, so direct F16/BF16 permutation introduces no rounding or
quantization. The TPMAP1 mapping format is shared with token_permutation.py.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from token_permutation import (
    COPY_CHUNK,
    SpikeError,
    TokenMap,
    complement_spans,
    copy_file,
    hash_equal_regions,
    load_map,
    pwrite_all,
    read_exact,
)


SAFETENSORS_LENGTH = struct.Struct("<Q")
MAX_HEADER_BYTES = 100 * 1024 * 1024

DTYPE_BYTES = {
    "BOOL": 1,
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
    "F8_E4M3FN": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

VOCAB_TENSORS = {
    "model.embed_tokens.weight",
    "lm_head.weight",
    "wte",
    "lm_head",
}


@dataclass(frozen=True)
class SafeTensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    data_offset: int
    byte_size: int

    @property
    def num_elements(self) -> int:
        elements = 1
        for dimension in self.shape:
            elements *= dimension
        return elements

    @property
    def ndims(self) -> int:
        return len(self.shape)

    @property
    def shape0(self) -> int:
        return self.shape[0] if self.shape else 0

    @property
    def shape1(self) -> int:
        return self.shape[1] if len(self.shape) > 1 else 0

    @property
    def element_bytes(self) -> int:
        return DTYPE_BYTES[self.dtype]

    @property
    def row_bytes(self) -> int:
        return self.byte_size // self.shape[0]


@dataclass(frozen=True)
class SafetensorsInfo:
    path: Path
    size: int
    header_bytes: int
    data_offset: int
    tensors: tuple[SafeTensor, ...]


def _json_object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise SpikeError(f"duplicate JSON key {key!r} in safetensors header")
        result[key] = value
    return result


def _integer(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SpikeError(f"{what} must be an integer")
    return value


def parse_safetensors(path: Path) -> SafetensorsInfo:
    size = path.stat().st_size
    if size < SAFETENSORS_LENGTH.size:
        raise SpikeError(f"{path}: too small to be a safetensors file")

    with path.open("rb") as file_obj:
        (header_bytes,) = SAFETENSORS_LENGTH.unpack(
            read_exact(file_obj, SAFETENSORS_LENGTH.size, "safetensors length")
        )
        if header_bytes == 0 or header_bytes > MAX_HEADER_BYTES:
            raise SpikeError(
                f"{path}: unsupported header length {header_bytes:,} bytes"
            )
        data_offset = SAFETENSORS_LENGTH.size + header_bytes
        if data_offset > size:
            raise SpikeError(f"{path}: header extends beyond the file")
        raw_header = read_exact(file_obj, header_bytes, "safetensors header")

    try:
        header = json.loads(
            raw_header.decode("utf-8"),
            object_pairs_hook=_json_object_without_duplicates,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SpikeError(f"{path}: invalid safetensors JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise SpikeError(f"{path}: safetensors header is not an object")

    data_bytes = size - data_offset
    tensors: list[SafeTensor] = []
    relative_spans: list[tuple[int, int, str]] = []
    for name, entry in header.items():
        if name == "__metadata__":
            if not isinstance(entry, dict):
                raise SpikeError(f"{path}: __metadata__ is not an object")
            continue
        if not isinstance(name, str) or not name:
            raise SpikeError(f"{path}: invalid tensor name")
        if not isinstance(entry, dict):
            raise SpikeError(f"{path}: tensor {name!r} metadata is not an object")

        dtype = entry.get("dtype")
        shape_value = entry.get("shape")
        offsets_value = entry.get("data_offsets")
        if not isinstance(dtype, str) or dtype not in DTYPE_BYTES:
            raise SpikeError(f"{path}: tensor {name!r} has unsupported dtype {dtype!r}")
        if not isinstance(shape_value, list):
            raise SpikeError(f"{path}: tensor {name!r} shape is not an array")
        shape = tuple(
            _integer(dimension, f"{name!r} shape dimension")
            for dimension in shape_value
        )
        if any(dimension < 0 for dimension in shape):
            raise SpikeError(f"{path}: tensor {name!r} has a negative dimension")
        if not isinstance(offsets_value, list) or len(offsets_value) != 2:
            raise SpikeError(f"{path}: tensor {name!r} has invalid data_offsets")
        start = _integer(offsets_value[0], f"{name!r} start offset")
        end = _integer(offsets_value[1], f"{name!r} end offset")
        if start < 0 or end < start or end > data_bytes:
            raise SpikeError(f"{path}: tensor {name!r} data is outside the file")

        elements = 1
        for dimension in shape:
            elements *= dimension
        expected_bytes = elements * DTYPE_BYTES[dtype]
        if end - start != expected_bytes:
            raise SpikeError(
                f"{path}: tensor {name!r} stores {end - start:,} bytes; "
                f"shape and dtype require {expected_bytes:,}"
            )
        tensors.append(
            SafeTensor(name, dtype, shape, data_offset + start, end - start)
        )
        relative_spans.append((start, end, name))

    for previous, current in zip(
        sorted(relative_spans), sorted(relative_spans)[1:]
    ):
        if current[0] < previous[1]:
            raise SpikeError(
                f"{path}: tensor payloads overlap: {previous[2]!r} and "
                f"{current[2]!r}"
            )
    if not tensors:
        raise SpikeError(f"{path}: no tensors found")

    return SafetensorsInfo(
        path=path,
        size=size,
        header_bytes=header_bytes,
        data_offset=data_offset,
        tensors=tuple(tensors),
    )


def vocabulary_tensors(
    info: SafetensorsInfo, vocab_size: int
) -> tuple[SafeTensor, ...]:
    targets = tuple(tensor for tensor in info.tensors if tensor.name in VOCAB_TENSORS)
    if not targets:
        raise SpikeError(f"{info.path}: no recognized vocabulary tensors")
    for tensor in targets:
        if len(tensor.shape) != 2 or tensor.shape[0] != vocab_size or tensor.shape[1] <= 0:
            raise SpikeError(
                f"{info.path}: vocabulary tensor {tensor.name!r} has "
                f"unexpected shape {list(tensor.shape)}"
            )
    if not any(
        tensor.name in {"model.embed_tokens.weight", "wte"}
        for tensor in targets
    ):
        raise SpikeError(f"{info.path}: input embedding tensor was not found")
    return targets


def permute_rows(
    source_fd: int,
    destination_fd: int,
    tensor: SafeTensor,
    token_map: TokenMap,
    inverse: bool,
) -> None:
    started = time.monotonic()
    assignments = (
        enumerate(token_map.old_to_new)
        if inverse
        else enumerate(token_map.new_to_old)
    )
    for destination_id, source_id in assignments:
        source_offset = tensor.data_offset + source_id * tensor.row_bytes
        destination_offset = tensor.data_offset + destination_id * tensor.row_bytes
        row = os.pread(source_fd, tensor.row_bytes, source_offset)
        if len(row) != tensor.row_bytes:
            raise SpikeError(
                f"short row read in {tensor.name}: "
                f"{len(row)}/{tensor.row_bytes}"
            )
        pwrite_all(destination_fd, row, destination_offset)
    elapsed = time.monotonic() - started
    rate = tensor.byte_size / max(elapsed, 1e-9) / (1024**2)
    action = "restored" if inverse else "permuted"
    print(
        f"{action} {tensor.name}: {tensor.shape[0]:,} x {tensor.shape[1]:,} "
        f"{tensor.dtype}, {tensor.byte_size:,} bytes in {elapsed:.1f}s "
        f"({rate:.1f} MiB/s)"
    )


def convert_safetensors(
    source: Path,
    destination: Path,
    map_path: Path,
    *,
    inverse: bool = False,
) -> None:
    info = parse_safetensors(source)
    token_map = load_map(map_path)
    targets = vocabulary_tensors(info, token_map.vocab_size)

    if destination.exists():
        raise SpikeError(f"refusing to overwrite existing output: {destination}")
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists():
        raise SpikeError(
            f"partial output already exists: {partial}; inspect/remove it explicitly"
        )
    if source.resolve() == destination.resolve():
        raise SpikeError("source and destination must differ")

    print(f"source:      {source}")
    print(f"destination: {destination}")
    print(f"file bytes:  {info.size:,}")
    print(f"vocabulary:  {token_map.vocab_size:,}")
    print(f"key id:      {token_map.key_id.hex()}")
    print(f"operation:   {'restore original rows' if inverse else 'permute rows'}")
    print("vocabulary tensors:")
    for tensor in targets:
        print(
            f"  {tensor.name}: {list(tensor.shape)} {tensor.dtype}, "
            f"{tensor.byte_size:,} bytes"
        )

    try:
        copy_file(source, partial)
        source_fd = -1
        destination_fd = -1
        try:
            source_fd = os.open(source, os.O_RDONLY)
            destination_fd = os.open(partial, os.O_RDWR)
            for tensor in targets:
                permute_rows(
                    source_fd, destination_fd, tensor, token_map, inverse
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


def verify_safetensors(source: Path, destination: Path, map_path: Path) -> None:
    source_info = parse_safetensors(source)
    destination_info = parse_safetensors(destination)
    token_map = load_map(map_path)
    if source_info.size != destination_info.size:
        raise SpikeError("source/destination size mismatch")
    if (
        source_info.header_bytes != destination_info.header_bytes
        or source_info.data_offset != destination_info.data_offset
        or source_info.tensors != destination_info.tensors
    ):
        raise SpikeError("source/destination safetensors metadata differs")
    targets = vocabulary_tensors(source_info, token_map.vocab_size)

    source_fd = os.open(source, os.O_RDONLY)
    destination_fd = os.open(destination, os.O_RDONLY)
    try:
        for tensor in targets:
            started = time.monotonic()
            for new_id, old_id in enumerate(token_map.new_to_old):
                source_row = os.pread(
                    source_fd,
                    tensor.row_bytes,
                    tensor.data_offset + old_id * tensor.row_bytes,
                )
                destination_row = os.pread(
                    destination_fd,
                    tensor.row_bytes,
                    tensor.data_offset + new_id * tensor.row_bytes,
                )
                if source_row != destination_row:
                    raise SpikeError(
                        f"{tensor.name}: row mismatch old={old_id}, new={new_id}"
                    )
            elapsed = time.monotonic() - started
            print(
                f"PASS row permutation: {tensor.name} "
                f"({tensor.shape[0]:,} {tensor.dtype} rows, {elapsed:.1f}s)"
            )

        non_vocab_spans = complement_spans(
            source_info.size,
            ((tensor.data_offset, tensor.byte_size) for tensor in targets),
        )
        source_hash, destination_hash = hash_equal_regions(
            source_fd, destination_fd, non_vocab_spans
        )
        if source_hash != destination_hash:
            raise SpikeError("non-vocabulary bytes differ")
        print(f"PASS non-vocabulary bytes: sha256 {source_hash}")
    finally:
        os.close(destination_fd)
        os.close(source_fd)


def print_safetensors(info: SafetensorsInfo) -> None:
    print(f"path:         {info.path}")
    print(f"bytes:        {info.size:,}")
    print(f"header bytes: {info.header_bytes:,}")
    print(f"tensors:      {len(info.tensors)}")
    print("vocabulary tensors:")
    found = False
    for tensor in info.tensors:
        if tensor.name in VOCAB_TENSORS:
            found = True
            print(
                f"  {tensor.name}: {list(tensor.shape)} {tensor.dtype}, "
                f"offset={tensor.data_offset}, bytes={tensor.byte_size:,}"
            )
    if not found:
        print("  none recognized")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect = subparsers.add_parser(
        "inspect", help="inspect a single-file safetensors checkpoint"
    )
    inspect.add_argument("safetensors", type=Path)

    convert = subparsers.add_parser(
        "convert", help="physically permute vocabulary-facing tensor rows"
    )
    convert.add_argument("--input", type=Path, required=True)
    convert.add_argument("--output", type=Path, required=True)
    convert.add_argument("--map", type=Path, required=True)
    convert.add_argument(
        "--inverse",
        action="store_true",
        help="restore a permuted checkpoint to original row order",
    )

    verify = subparsers.add_parser(
        "verify", help="verify row permutation and all remaining bytes"
    )
    verify.add_argument("--input", type=Path, required=True)
    verify.add_argument("--output", type=Path, required=True)
    verify.add_argument("--map", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "inspect":
        print_safetensors(parse_safetensors(args.safetensors))
    elif args.command == "convert":
        convert_safetensors(
            args.input, args.output, args.map, inverse=args.inverse
        )
    elif args.command == "verify":
        verify_safetensors(args.input, args.output, args.map)
    else:
        raise AssertionError(args.command)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, SpikeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
