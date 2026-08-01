#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

"""Keyed vocabulary permutations for int-llm MGW files.

This is an isolated research spike, not a cryptographic product.

The mapping is a deterministic, collision-free permutation of token IDs:

    old_to_new[old_id] = secret_id
    new_to_old[secret_id] = old_id

For a physically permuted model, vocabulary-facing matrix rows are rewritten as:

    new_matrix[old_to_new[old_id]] = old_matrix[old_id]

All transformer-layer tensors remain byte-identical.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable


MGW_HEADER = struct.Struct("<4sIIIQQ32s")
MGW_CONFIG = struct.Struct("<16i")
MGW_INDEX = struct.Struct("<64sQQIIII")
MAP_HEADER = struct.Struct("<8sII16s32s")

MGW_MAGIC = b"MGW\0"
MGW_VERSION = 1
MGW_ENDIAN_TAG = 0x01020304
MAP_MAGIC = b"TPMAP1\0\0"
MAP_VERSION = 1

VOCAB_TENSORS = {
    "model.embed_tokens.weight",
    "lm_head.weight",
    "wte",
    "lm_head",
}

COPY_CHUNK = 16 * 1024 * 1024


class SpikeError(RuntimeError):
    pass


@dataclass(frozen=True)
class Tensor:
    name: str
    num_elements: int
    data_offset: int
    ndims: int
    shape0: int
    shape1: int

    @property
    def byte_size(self) -> int:
        return self.num_elements * 8


@dataclass(frozen=True)
class MgwInfo:
    path: Path
    size: int
    num_tensors: int
    index_offset: int
    data_offset: int
    hidden_dim: int
    vocab_size: int
    lm_head_tied: bool
    tensors: tuple[Tensor, ...]


@dataclass(frozen=True)
class TokenMap:
    vocab_size: int
    key_id: bytes
    old_to_new: tuple[int, ...]
    new_to_old: tuple[int, ...]


def read_exact(file_obj: BinaryIO, size: int, what: str) -> bytes:
    data = file_obj.read(size)
    if len(data) != size:
        raise SpikeError(f"short read for {what}: {len(data)}/{size} bytes")
    return data


def parse_mgw(path: Path) -> MgwInfo:
    size = path.stat().st_size
    if size < MGW_HEADER.size + MGW_CONFIG.size:
        raise SpikeError(f"{path}: too small to be an MGW file")

    with path.open("rb") as file_obj:
        (
            magic,
            version,
            endian_tag,
            num_tensors,
            index_offset,
            data_offset,
            _reserved,
        ) = MGW_HEADER.unpack(read_exact(file_obj, MGW_HEADER.size, "MGW header"))
        if magic != MGW_MAGIC:
            raise SpikeError(f"{path}: bad MGW magic")
        if version != MGW_VERSION:
            raise SpikeError(f"{path}: unsupported MGW version {version}")
        if endian_tag != MGW_ENDIAN_TAG:
            raise SpikeError(
                f"{path}: not a little-endian/native MGW for this spike "
                f"(tag 0x{endian_tag:08x})"
            )

        config_values = MGW_CONFIG.unpack(
            read_exact(file_obj, MGW_CONFIG.size, "MGW config")
        )
        hidden_dim = config_values[0]
        vocab_size = config_values[6]
        lm_head_tied = bool(config_values[9])
        if hidden_dim <= 0 or vocab_size <= 1:
            raise SpikeError(
                f"{path}: invalid hidden_dim={hidden_dim}, vocab_size={vocab_size}"
            )

        index_bytes = num_tensors * MGW_INDEX.size
        if index_offset > size or index_bytes > size - index_offset:
            raise SpikeError(f"{path}: tensor index is outside the file")
        if data_offset > size:
            raise SpikeError(f"{path}: data offset is outside the file")

        file_obj.seek(index_offset)
        tensors: list[Tensor] = []
        names: set[str] = set()
        for index in range(num_tensors):
            raw = read_exact(file_obj, MGW_INDEX.size, f"tensor index {index}")
            (
                raw_name,
                num_elements,
                tensor_offset,
                ndims,
                shape0,
                shape1,
                _tensor_reserved,
            ) = MGW_INDEX.unpack(raw)
            name = raw_name.split(b"\0", 1)[0].decode("ascii", errors="strict")
            if not name:
                raise SpikeError(f"{path}: empty tensor name at index {index}")
            if name in names:
                raise SpikeError(f"{path}: duplicate tensor name {name!r}")
            names.add(name)
            if ndims not in (1, 2):
                raise SpikeError(f"{path}: tensor {name!r} has ndims={ndims}")
            expected = shape0 if ndims == 1 else shape0 * shape1
            if num_elements != expected:
                raise SpikeError(
                    f"{path}: tensor {name!r} element count {num_elements} "
                    f"does not match shape"
                )
            byte_size = num_elements * 8
            if tensor_offset > size or byte_size > size - tensor_offset:
                raise SpikeError(f"{path}: tensor {name!r} is outside the file")
            if tensor_offset % 8:
                raise SpikeError(f"{path}: tensor {name!r} is not 8-byte aligned")
            tensors.append(
                Tensor(name, num_elements, tensor_offset, ndims, shape0, shape1)
            )

    return MgwInfo(
        path=path,
        size=size,
        num_tensors=num_tensors,
        index_offset=index_offset,
        data_offset=data_offset,
        hidden_dim=hidden_dim,
        vocab_size=vocab_size,
        lm_head_tied=lm_head_tied,
        tensors=tuple(tensors),
    )


class Blake2Counter:
    """Deterministic keyed 64-bit stream with stable, explicit construction."""

    def __init__(self, key: bytes) -> None:
        if not key:
            raise SpikeError("key file is empty")
        self._key = hashlib.sha256(
            b"int-llm-token-permutation-v1\0" + key
        ).digest()
        self._counter = 0

    def next_u64(self) -> int:
        digest = hashlib.blake2b(
            self._counter.to_bytes(8, "little"),
            digest_size=8,
            key=self._key,
            person=b"MGWTP-v1",
        ).digest()
        self._counter += 1
        return int.from_bytes(digest, "little")

    def below(self, upper_exclusive: int) -> int:
        if upper_exclusive <= 0:
            raise ValueError("upper_exclusive must be positive")
        full_range = 1 << 64
        limit = full_range - (full_range % upper_exclusive)
        while True:
            candidate = self.next_u64()
            if candidate < limit:
                return candidate % upper_exclusive


def generate_map(vocab_size: int, key: bytes) -> TokenMap:
    if vocab_size <= 1 or vocab_size > 0xFFFFFFFF:
        raise SpikeError(f"unsupported vocabulary size {vocab_size}")
    stream = Blake2Counter(key)
    new_to_old = list(range(vocab_size))
    for index in range(vocab_size - 1, 0, -1):
        other = stream.below(index + 1)
        new_to_old[index], new_to_old[other] = (
            new_to_old[other],
            new_to_old[index],
        )

    old_to_new = [0] * vocab_size
    for new_id, old_id in enumerate(new_to_old):
        old_to_new[old_id] = new_id

    key_id = hashlib.sha256(key).digest()[:16]
    return TokenMap(
        vocab_size,
        key_id,
        tuple(old_to_new),
        tuple(new_to_old),
    )


def map_payload(token_map: TokenMap) -> bytes:
    values = token_map.old_to_new + token_map.new_to_old
    return struct.pack(f"<{len(values)}I", *values)


def write_map(path: Path, token_map: TokenMap) -> None:
    payload = map_payload(token_map)
    digest = hashlib.sha256(payload).digest()
    header = MAP_HEADER.pack(
        MAP_MAGIC,
        MAP_VERSION,
        token_map.vocab_size,
        token_map.key_id,
        digest,
    )
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise SpikeError(f"refusing to overwrite existing map: {path}") from exc
    with os.fdopen(fd, "wb") as file_obj:
        file_obj.write(header)
        file_obj.write(payload)
        file_obj.flush()
        os.fsync(file_obj.fileno())


def validate_bijection(token_map: TokenMap) -> None:
    vocab_size = token_map.vocab_size
    if len(token_map.old_to_new) != vocab_size:
        raise SpikeError("old_to_new length mismatch")
    if len(token_map.new_to_old) != vocab_size:
        raise SpikeError("new_to_old length mismatch")
    seen = bytearray(vocab_size)
    for old_id, new_id in enumerate(token_map.old_to_new):
        if new_id >= vocab_size:
            raise SpikeError(f"mapping out of range: {old_id} -> {new_id}")
        if seen[new_id]:
            raise SpikeError(f"mapping collision at secret ID {new_id}")
        seen[new_id] = 1
        if token_map.new_to_old[new_id] != old_id:
            raise SpikeError(f"inverse mismatch for old ID {old_id}")


def load_map(path: Path) -> TokenMap:
    size = path.stat().st_size
    with path.open("rb") as file_obj:
        (
            magic,
            version,
            vocab_size,
            key_id,
            expected_digest,
        ) = MAP_HEADER.unpack(read_exact(file_obj, MAP_HEADER.size, "map header"))
        if magic != MAP_MAGIC:
            raise SpikeError(f"{path}: bad token-map magic")
        if version != MAP_VERSION:
            raise SpikeError(f"{path}: unsupported token-map version {version}")
        expected_size = MAP_HEADER.size + vocab_size * 8
        if size != expected_size:
            raise SpikeError(
                f"{path}: wrong size {size}; expected {expected_size}"
            )
        payload = read_exact(file_obj, vocab_size * 8, "token-map arrays")
        if hashlib.sha256(payload).digest() != expected_digest:
            raise SpikeError(f"{path}: token-map digest mismatch")
        values = struct.unpack(f"<{vocab_size * 2}I", payload)
    token_map = TokenMap(
        vocab_size,
        key_id,
        tuple(values[:vocab_size]),
        tuple(values[vocab_size:]),
    )
    validate_bijection(token_map)
    return token_map


def vocabulary_tensors(info: MgwInfo) -> tuple[Tensor, ...]:
    result = tuple(tensor for tensor in info.tensors if tensor.name in VOCAB_TENSORS)
    if not result:
        raise SpikeError(f"{info.path}: no recognized vocabulary tensors")
    for tensor in result:
        if (
            tensor.ndims != 2
            or tensor.shape0 != info.vocab_size
            or tensor.shape1 <= 0
        ):
            raise SpikeError(
                f"{info.path}: vocabulary tensor {tensor.name!r} has "
                f"unexpected shape [{tensor.shape0}, {tensor.shape1}]"
            )

    has_embedding = any(
        tensor.name in {"model.embed_tokens.weight", "wte"} for tensor in result
    )
    has_head = any(tensor.name in {"lm_head.weight", "lm_head"} for tensor in result)
    if not has_embedding:
        raise SpikeError(f"{info.path}: input embedding tensor was not found")
    if not info.lm_head_tied and not has_head:
        raise SpikeError(f"{info.path}: untied output head tensor was not found")
    return result


def copy_file(source: Path, partial: Path) -> None:
    started = time.monotonic()
    with source.open("rb") as src, partial.open("xb") as dst:
        shutil.copyfileobj(src, dst, length=COPY_CHUNK)
        dst.flush()
        os.fsync(dst.fileno())
    elapsed = time.monotonic() - started
    rate = source.stat().st_size / max(elapsed, 1e-9) / (1024**2)
    print(f"copied {source.stat().st_size:,} bytes in {elapsed:.1f}s ({rate:.1f} MiB/s)")


def pwrite_all(fd: int, data: bytes, offset: int) -> None:
    written = 0
    while written < len(data):
        count = os.pwrite(fd, data[written:], offset + written)
        if count <= 0:
            raise SpikeError(f"short pwrite at offset {offset + written}")
        written += count


def permute_tensor_rows(
    source_fd: int,
    destination_fd: int,
    tensor: Tensor,
    token_map: TokenMap,
    inverse: bool,
) -> None:
    row_bytes = tensor.shape1 * 8
    started = time.monotonic()
    if inverse:
        # Restore original row old_id from its physical location P(old_id).
        assignments = enumerate(token_map.old_to_new)
    else:
        # Write physical row new_id from original row P^-1(new_id).
        assignments = enumerate(token_map.new_to_old)
    for destination_id, source_id in assignments:
        source_offset = tensor.data_offset + source_id * row_bytes
        destination_offset = tensor.data_offset + destination_id * row_bytes
        row = os.pread(source_fd, row_bytes, source_offset)
        if len(row) != row_bytes:
            raise SpikeError(
                f"short row read in {tensor.name}: {len(row)}/{row_bytes}"
            )
        pwrite_all(destination_fd, row, destination_offset)
    elapsed = time.monotonic() - started
    rate = tensor.byte_size / max(elapsed, 1e-9) / (1024**2)
    action = "restored" if inverse else "permuted"
    print(
        f"{action} {tensor.name}: {tensor.shape0:,} x {tensor.shape1:,}, "
        f"{tensor.byte_size:,} bytes in {elapsed:.1f}s ({rate:.1f} MiB/s)"
    )


def convert_mgw(
    source: Path,
    destination: Path,
    map_path: Path,
    *,
    inverse: bool = False,
) -> None:
    info = parse_mgw(source)
    token_map = load_map(map_path)
    if token_map.vocab_size != info.vocab_size:
        raise SpikeError(
            f"map vocabulary {token_map.vocab_size} != model vocabulary "
            f"{info.vocab_size}"
        )
    targets = vocabulary_tensors(info)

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
    print(f"model bytes: {info.size:,}")
    print(f"vocabulary:  {info.vocab_size:,}")
    print(f"key id:      {token_map.key_id.hex()}")
    print(f"operation:   {'restore original rows' if inverse else 'permute rows'}")
    print("vocabulary tensors:")
    for tensor in targets:
        print(
            f"  {tensor.name}: [{tensor.shape0}, {tensor.shape1}], "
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
                permute_tensor_rows(
                    source_fd,
                    destination_fd,
                    tensor,
                    token_map,
                    inverse,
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


def hash_equal_regions(
    source_fd: int,
    destination_fd: int,
    spans: Iterable[tuple[int, int]],
) -> tuple[str, str]:
    source_hash = hashlib.sha256()
    destination_hash = hashlib.sha256()
    for offset, length in spans:
        position = offset
        remaining = length
        while remaining:
            amount = min(remaining, COPY_CHUNK)
            source_data = os.pread(source_fd, amount, position)
            destination_data = os.pread(destination_fd, amount, position)
            if len(source_data) != amount or len(destination_data) != amount:
                raise SpikeError(f"short verification read at offset {position}")
            source_hash.update(source_data)
            destination_hash.update(destination_data)
            position += amount
            remaining -= amount
    return source_hash.hexdigest(), destination_hash.hexdigest()


def complement_spans(size: int, excluded: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for offset, length in sorted(excluded):
        end = offset + length
        if not merged or offset > merged[-1][1]:
            merged.append((offset, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    spans: list[tuple[int, int]] = []
    position = 0
    for offset, end in merged:
        if position < offset:
            spans.append((position, offset - position))
        position = max(position, end)
    if position < size:
        spans.append((position, size - position))
    return spans


def verify_mgw(source: Path, destination: Path, map_path: Path) -> None:
    source_info = parse_mgw(source)
    destination_info = parse_mgw(destination)
    token_map = load_map(map_path)
    if token_map.vocab_size != source_info.vocab_size:
        raise SpikeError("token-map vocabulary does not match source model")
    if source_info.size != destination_info.size:
        raise SpikeError("source/destination size mismatch")
    if source_info.tensors != destination_info.tensors:
        raise SpikeError("source/destination tensor indexes differ")
    source_targets = vocabulary_tensors(source_info)

    source_fd = os.open(source, os.O_RDONLY)
    destination_fd = os.open(destination, os.O_RDONLY)
    try:
        for tensor in source_targets:
            row_bytes = tensor.shape1 * 8
            started = time.monotonic()
            for new_id, old_id in enumerate(token_map.new_to_old):
                source_row = os.pread(
                    source_fd,
                    row_bytes,
                    tensor.data_offset + old_id * row_bytes,
                )
                destination_row = os.pread(
                    destination_fd,
                    row_bytes,
                    tensor.data_offset + new_id * row_bytes,
                )
                if source_row != destination_row:
                    raise SpikeError(
                        f"{tensor.name}: row mismatch old={old_id}, new={new_id}"
                    )
            elapsed = time.monotonic() - started
            print(
                f"PASS row permutation: {tensor.name} "
                f"({tensor.shape0:,} rows, {elapsed:.1f}s)"
            )

        non_vocab_spans = complement_spans(
            source_info.size,
            ((tensor.data_offset, tensor.byte_size) for tensor in source_targets),
        )
        source_hash, destination_hash = hash_equal_regions(
            source_fd,
            destination_fd,
            non_vocab_spans,
        )
        if source_hash != destination_hash:
            raise SpikeError("non-vocabulary bytes differ")
        print(f"PASS non-vocabulary bytes: sha256 {source_hash}")
    finally:
        os.close(destination_fd)
        os.close(source_fd)


def parse_ids(values: list[str]) -> list[int]:
    result: list[int] = []
    for value in values:
        for item in value.replace(",", " ").split():
            try:
                result.append(int(item, 10))
            except ValueError as exc:
                raise SpikeError(f"invalid token ID {item!r}") from exc
    if not result:
        raise SpikeError("at least one token ID is required")
    return result


def print_mgw(info: MgwInfo) -> None:
    print(f"path:          {info.path}")
    print(f"bytes:         {info.size:,}")
    print(f"tensors:       {info.num_tensors}")
    print(f"hidden_dim:     {info.hidden_dim}")
    print(f"vocab_size:     {info.vocab_size}")
    print(f"lm_head_tied:   {int(info.lm_head_tied)}")
    print("vocabulary tensors:")
    for tensor in vocabulary_tensors(info):
        print(
            f"  {tensor.name}: [{tensor.shape0}, {tensor.shape1}], "
            f"offset={tensor.data_offset}, bytes={tensor.byte_size:,}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser("create-map", help="create a keyed permutation")
    create.add_argument("--vocab", type=int, required=True)
    create.add_argument("--key-file", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)

    inspect_map = subparsers.add_parser("inspect-map", help="validate/show a map")
    inspect_map.add_argument("map", type=Path)

    map_ids = subparsers.add_parser("map-ids", help="map old IDs to secret IDs")
    map_ids.add_argument("--map", type=Path, required=True)
    map_ids.add_argument("ids", nargs="+")

    unmap_ids = subparsers.add_parser(
        "unmap-ids", help="map secret IDs back to original IDs"
    )
    unmap_ids.add_argument("--map", type=Path, required=True)
    unmap_ids.add_argument("ids", nargs="+")

    inspect_mgw = subparsers.add_parser("inspect-mgw", help="inspect an MGW")
    inspect_mgw.add_argument("mgw", type=Path)

    convert = subparsers.add_parser(
        "convert-mgw", help="physically permute vocabulary-facing MGW rows"
    )
    convert.add_argument("--input", type=Path, required=True)
    convert.add_argument("--output", type=Path, required=True)
    convert.add_argument("--map", type=Path, required=True)
    convert.add_argument(
        "--inverse",
        action="store_true",
        help="restore a permuted MGW to original vocabulary-row order",
    )

    verify = subparsers.add_parser(
        "verify-mgw", help="verify row permutation and unchanged remaining bytes"
    )
    verify.add_argument("--input", type=Path, required=True)
    verify.add_argument("--output", type=Path, required=True)
    verify.add_argument("--map", type=Path, required=True)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "create-map":
        key = args.key_file.read_bytes()
        token_map = generate_map(args.vocab, key)
        write_map(args.output, token_map)
        print(f"created:    {args.output}")
        print(f"vocabulary: {token_map.vocab_size}")
        print(f"key id:     {token_map.key_id.hex()}")
        print(
            f"map bytes:  {MAP_HEADER.size + token_map.vocab_size * 8:,}"
        )
    elif args.command == "inspect-map":
        token_map = load_map(args.map)
        moved = sum(
            old_id != new_id
            for old_id, new_id in enumerate(token_map.old_to_new)
        )
        print(f"path:       {args.map}")
        print(f"vocabulary: {token_map.vocab_size}")
        print(f"key id:     {token_map.key_id.hex()}")
        print(f"moved IDs:  {moved}/{token_map.vocab_size}")
    elif args.command in {"map-ids", "unmap-ids"}:
        token_map = load_map(args.map)
        ids = parse_ids(args.ids)
        table = (
            token_map.old_to_new
            if args.command == "map-ids"
            else token_map.new_to_old
        )
        for token_id in ids:
            if token_id < 0 or token_id >= token_map.vocab_size:
                raise SpikeError(
                    f"token ID {token_id} outside [0, {token_map.vocab_size})"
                )
        print(" ".join(str(table[token_id]) for token_id in ids))
    elif args.command == "inspect-mgw":
        print_mgw(parse_mgw(args.mgw))
    elif args.command == "convert-mgw":
        convert_mgw(args.input, args.output, args.map, inverse=args.inverse)
    elif args.command == "verify-mgw":
        verify_mgw(args.input, args.output, args.map)
    else:
        raise AssertionError(args.command)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, SpikeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
