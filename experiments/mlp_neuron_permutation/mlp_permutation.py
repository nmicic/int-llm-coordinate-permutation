#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

"""Exact MLP-neuron permutations for int-llm MGW checkpoints.

For each layer, a permutation P is applied to the intermediate-neuron axis.
Input projection rows and matching output projection columns move together:

    new_input_projection[P(i), :] = old_input_projection[i, :]
    new_output_projection[:, P(i)] = old_output_projection[:, i]

MicroGPT uses fc1/ReLU/fc2. Llama-family checkpoints use coordinated
gate_proj/up_proj/SwiGLU/down_proj tensors. All stored values remain int64_t
Q16.48 bytes; this tool performs no arithmetic on them.

This is an exploratory spike, not part of the public token-permutation claim.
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

try:
    import numpy as np
except ImportError:  # The toy path has a dependency-free fallback.
    np = None


MICROGPT_PATTERN = re.compile(r"^layers\.(\d+)\.(mlp_fc1|mlp_fc2)$")
LLAMA_PATTERN = re.compile(
    r"^model\.layers\.(\d+)\.mlp\."
    r"(gate_proj|up_proj|down_proj)\.weight$"
)
MLP_ORDER_FORMAT = "int-llm-mlp-order-v1"
MLP_ORDER_DOMAIN = b"int-llm-explicit-mlp-order-v1\0"


@dataclass(frozen=True)
class MlpPlan:
    family: str
    layer: int
    intermediate_dim: int
    hidden_dim: int
    row_tensors: tuple[Tensor, ...]
    column_tensor: Tensor

    @property
    def tensors(self) -> tuple[Tensor, ...]:
        return self.row_tensors + (self.column_tensor,)


def _require_matrix(tensor: Tensor) -> None:
    if tensor.ndims != 2 or tensor.shape0 <= 0 or tensor.shape1 <= 0:
        raise SpikeError(f"{tensor.name!r} is not a non-empty matrix")


def discover_mlp_plans(info: MgwInfo) -> tuple[MlpPlan, ...]:
    microgpt: dict[int, dict[str, Tensor]] = {}
    llama: dict[int, dict[str, Tensor]] = {}
    for tensor in info.tensors:
        micro_match = MICROGPT_PATTERN.fullmatch(tensor.name)
        if micro_match:
            microgpt.setdefault(int(micro_match.group(1)), {})[
                micro_match.group(2)
            ] = tensor
            continue
        llama_match = LLAMA_PATTERN.fullmatch(tensor.name)
        if llama_match:
            llama.setdefault(int(llama_match.group(1)), {})[
                llama_match.group(2)
            ] = tensor

    if microgpt and llama:
        raise SpikeError(f"{info.path}: mixed MicroGPT and Llama MLP naming")
    if not microgpt and not llama:
        raise SpikeError(f"{info.path}: no recognized MLP tensors")

    plans: list[MlpPlan] = []
    if microgpt:
        for layer, tensors in sorted(microgpt.items()):
            if set(tensors) != {"mlp_fc1", "mlp_fc2"}:
                raise SpikeError(
                    f"{info.path}: layer {layer} has incomplete MicroGPT MLP "
                    f"tensor set {sorted(tensors)}"
                )
            fc1 = tensors["mlp_fc1"]
            fc2 = tensors["mlp_fc2"]
            _require_matrix(fc1)
            _require_matrix(fc2)
            if fc2.shape0 != fc1.shape1 or fc2.shape1 != fc1.shape0:
                raise SpikeError(
                    f"{info.path}: incompatible layer {layer} MLP shapes "
                    f"[{fc1.shape0}, {fc1.shape1}] and "
                    f"[{fc2.shape0}, {fc2.shape1}]"
                )
            plans.append(
                MlpPlan(
                    "microgpt",
                    layer,
                    fc1.shape0,
                    fc1.shape1,
                    (fc1,),
                    fc2,
                )
            )
    else:
        required = {"gate_proj", "up_proj", "down_proj"}
        for layer, tensors in sorted(llama.items()):
            if set(tensors) != required:
                raise SpikeError(
                    f"{info.path}: layer {layer} has incomplete Llama MLP "
                    f"tensor set {sorted(tensors)}"
                )
            gate = tensors["gate_proj"]
            up = tensors["up_proj"]
            down = tensors["down_proj"]
            for tensor in (gate, up, down):
                _require_matrix(tensor)
            if (
                gate.shape0 != up.shape0
                or gate.shape1 != up.shape1
                or down.shape0 != gate.shape1
                or down.shape1 != gate.shape0
            ):
                raise SpikeError(
                    f"{info.path}: incompatible layer {layer} gate/up/down "
                    "shapes"
                )
            plans.append(
                MlpPlan(
                    "llama",
                    layer,
                    gate.shape0,
                    gate.shape1,
                    (gate, up),
                    down,
                )
            )
    return tuple(plans)


def derive_layer_map(base_key: bytes, plan: MlpPlan) -> TokenMap:
    if not base_key:
        raise SpikeError("key file is empty")
    domain = (
        b"int-llm-mlp-neuron-permutation-v1\0"
        + plan.family.encode("ascii")
        + b"\0"
        + plan.layer.to_bytes(4, "little")
        + plan.intermediate_dim.to_bytes(4, "little")
    )
    layer_key = hmac.new(base_key, domain, hashlib.sha256).digest()
    return generate_map(plan.intermediate_dim, layer_key)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        while chunk := file_obj.read(COPY_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def load_explicit_layer_maps(
    path: Path,
    plans: tuple[MlpPlan, ...],
    *,
    source: Path | None = None,
    require_source_hash: bool = True,
) -> dict[int, TokenMap]:
    """Load a complete, source-bound per-layer physical neuron order.

    ``new_to_old[j]`` names the original neuron stored at physical position
    ``j``.  The optional metadata object is retained for profile/layout tools
    but deliberately ignored by this converter.
    """

    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SpikeError(f"{path}: invalid UTF-8 JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise SpikeError(f"{path}: top-level JSON value must be an object")

    required = {"format", "source_sha256", "layers"}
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
    if document["format"] != MLP_ORDER_FORMAT:
        raise SpikeError(
            f"{path}: unsupported format {document['format']!r}; "
            f"expected {MLP_ORDER_FORMAT!r}"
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
    if "metadata" in document and not isinstance(document["metadata"], dict):
        raise SpikeError(f"{path}: metadata must be a JSON object")

    layer_documents = document["layers"]
    if not isinstance(layer_documents, list):
        raise SpikeError(f"{path}: layers must be a JSON array")
    expected_by_layer = {plan.layer: plan for plan in plans}
    if len(layer_documents) != len(expected_by_layer):
        raise SpikeError(
            f"{path}: layer count {len(layer_documents)} != expected "
            f"{len(expected_by_layer)}"
        )

    maps: dict[int, TokenMap] = {}
    for position, layer_document in enumerate(layer_documents):
        if not isinstance(layer_document, dict):
            raise SpikeError(f"{path}: layers[{position}] must be an object")
        expected_fields = {
            "family",
            "layer",
            "intermediate_dim",
            "new_to_old",
        }
        if set(layer_document) != expected_fields:
            raise SpikeError(
                f"{path}: layers[{position}] fields must be "
                f"{sorted(expected_fields)}"
            )
        layer = layer_document["layer"]
        if type(layer) is not int or layer not in expected_by_layer:
            raise SpikeError(f"{path}: unsupported or duplicate layer {layer!r}")
        if layer in maps:
            raise SpikeError(f"{path}: duplicate layer {layer}")
        plan = expected_by_layer[layer]
        if layer_document["family"] != plan.family:
            raise SpikeError(
                f"{path}: layer {layer} family differs from checkpoint"
            )
        if layer_document["intermediate_dim"] != plan.intermediate_dim:
            raise SpikeError(
                f"{path}: layer {layer} intermediate_dim differs from checkpoint"
            )

        values = layer_document["new_to_old"]
        if not isinstance(values, list) or len(values) != plan.intermediate_dim:
            actual = len(values) if isinstance(values, list) else "non-array"
            raise SpikeError(
                f"{path}: layer {layer} new_to_old length {actual} != "
                f"{plan.intermediate_dim}"
            )
        seen = bytearray(plan.intermediate_dim)
        new_to_old: list[int] = []
        for new_id, old_id in enumerate(values):
            if type(old_id) is not int:
                raise SpikeError(
                    f"{path}: layer {layer} new_to_old[{new_id}] "
                    "must be an integer"
                )
            if old_id < 0 or old_id >= plan.intermediate_dim:
                raise SpikeError(
                    f"{path}: layer {layer} new_to_old[{new_id}]={old_id} "
                    f"outside [0, {plan.intermediate_dim})"
                )
            if seen[old_id]:
                raise SpikeError(
                    f"{path}: layer {layer} duplicates original neuron {old_id}"
                )
            seen[old_id] = 1
            new_to_old.append(old_id)

        old_to_new = [0] * plan.intermediate_dim
        for new_id, old_id in enumerate(new_to_old):
            old_to_new[old_id] = new_id
        canonical = struct.pack(
            f"<{plan.intermediate_dim + 2}I",
            plan.layer,
            plan.intermediate_dim,
            *new_to_old,
        )
        order_id = hashlib.sha256(MLP_ORDER_DOMAIN + canonical).digest()[:16]
        maps[layer] = TokenMap(
            vocab_size=plan.intermediate_dim,
            key_id=order_id,
            old_to_new=tuple(old_to_new),
            new_to_old=tuple(new_to_old),
        )
    return maps


def resolve_layer_maps(
    plans: tuple[MlpPlan, ...],
    source: Path,
    *,
    key_path: Path | None,
    permutation_path: Path | None,
    inverse: bool,
) -> tuple[dict[int, TokenMap], str]:
    if (key_path is None) == (permutation_path is None):
        raise SpikeError("provide exactly one of key_path or permutation_path")
    if permutation_path is not None:
        maps = load_explicit_layer_maps(
            permutation_path,
            plans,
            source=source,
            require_source_hash=not inverse,
        )
        return maps, f"explicit order {permutation_path}"

    assert key_path is not None
    base_key = key_path.read_bytes()
    if not base_key:
        raise SpikeError("key file is empty")
    return (
        {plan.layer: derive_layer_map(base_key, plan) for plan in plans},
        f"key {hashlib.sha256(base_key).hexdigest()[:32]}",
    )


def source_indices(token_map: TokenMap, inverse: bool) -> tuple[int, ...]:
    return token_map.old_to_new if inverse else token_map.new_to_old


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


def permute_rows_numpy(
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


def permute_columns_numpy(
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


def permute_rows_python(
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


def permute_columns_python(
    source_fd: int,
    destination_fd: int,
    tensor: Tensor,
    indices: tuple[int, ...],
) -> None:
    row_bytes = tensor.shape1 * 8
    for row in range(tensor.shape0):
        source_row = os.pread(
            source_fd, row_bytes, tensor.data_offset + row * row_bytes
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
            permute_columns_numpy(source, destination, tensor, indices)
        else:
            permute_rows_numpy(source, destination, tensor, indices)
        engine = "numpy"
    else:
        if columns:
            permute_columns_python(source_fd, destination_fd, tensor, indices)
        else:
            permute_rows_python(source_fd, destination_fd, tensor, indices)
        engine = "python"
    elapsed = time.monotonic() - started
    rate = tensor.byte_size / max(elapsed, 1e-9) / (1024**2)
    axis = "columns" if columns else "rows"
    print(
        f"  {tensor.name}: {axis}, {tensor.byte_size:,} bytes in "
        f"{elapsed:.2f}s ({rate:.1f} MiB/s, {engine})"
    )


def convert_mlp(
    source: Path,
    destination: Path,
    key_path: Path | None = None,
    *,
    permutation_path: Path | None = None,
    inverse: bool = False,
) -> None:
    info = parse_mgw(source)
    plans = discover_mlp_plans(info)
    layer_maps, map_description = resolve_layer_maps(
        plans,
        source,
        key_path=key_path,
        permutation_path=permutation_path,
        inverse=inverse,
    )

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
    print(f"operation:    {'restore neurons' if inverse else 'permute neurons'}")
    print(f"map source:   {map_description}")

    try:
        copy_file(source, partial)
        source_fd = -1
        destination_fd = -1
        try:
            source_fd = os.open(source, os.O_RDONLY)
            destination_fd = os.open(partial, os.O_RDWR)
            for plan in plans:
                token_map = layer_maps[plan.layer]
                indices = source_indices(token_map, inverse)
                moved = sum(
                    old_id != new_id
                    for old_id, new_id in enumerate(token_map.old_to_new)
                )
                print(
                    f"layer {plan.layer}: {moved}/{plan.intermediate_dim} "
                    "neurons moved"
                )
                for tensor in plan.row_tensors:
                    transform_tensor(
                        source,
                        partial,
                        source_fd,
                        destination_fd,
                        tensor,
                        indices,
                        columns=False,
                    )
                transform_tensor(
                    source,
                    partial,
                    source_fd,
                    destination_fd,
                    plan.column_tensor,
                    indices,
                    columns=True,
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


def _verify_rows_numpy(
    source: Path,
    destination: Path,
    tensor: Tensor,
    indices: tuple[int, ...],
) -> None:
    src = _numpy_matrix(source, tensor, "r")
    dst = _numpy_matrix(destination, tensor, "r")
    index_array = np.asarray(indices, dtype=np.intp)
    chunk_rows = _chunk_rows(tensor)
    for begin in range(0, tensor.shape0, chunk_rows):
        end = min(begin + chunk_rows, tensor.shape0)
        if not np.array_equal(dst[begin:end, :], src[index_array[begin:end], :]):
            raise SpikeError(f"{tensor.name}: prescribed row permutation differs")
    del dst
    del src


def _verify_columns_numpy(
    source: Path,
    destination: Path,
    tensor: Tensor,
    indices: tuple[int, ...],
) -> None:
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
                f"{tensor.name}: prescribed column permutation differs"
            )
    del dst
    del src


def _verify_rows_python(
    source_fd: int,
    destination_fd: int,
    tensor: Tensor,
    indices: tuple[int, ...],
) -> None:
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


def _verify_columns_python(
    source_fd: int,
    destination_fd: int,
    tensor: Tensor,
    indices: tuple[int, ...],
) -> None:
    row_bytes = tensor.shape1 * 8
    for row in range(tensor.shape0):
        source_row = os.pread(
            source_fd, row_bytes, tensor.data_offset + row * row_bytes
        )
        destination_row = os.pread(
            destination_fd, row_bytes, tensor.data_offset + row * row_bytes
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


def verify_mlp(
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
    plans = discover_mlp_plans(source_info)
    layer_maps, _map_description = resolve_layer_maps(
        plans,
        source,
        key_path=key_path,
        permutation_path=permutation_path,
        inverse=False,
    )

    source_fd = os.open(source, os.O_RDONLY)
    destination_fd = os.open(destination, os.O_RDONLY)
    try:
        for plan in plans:
            token_map = layer_maps[plan.layer]
            indices = token_map.new_to_old
            for tensor in plan.row_tensors:
                if np is not None:
                    _verify_rows_numpy(source, destination, tensor, indices)
                else:
                    _verify_rows_python(
                        source_fd, destination_fd, tensor, indices
                    )
                print(f"PASS rows: {tensor.name} ({tensor.shape0:,})")
            if np is not None:
                _verify_columns_numpy(
                    source, destination, plan.column_tensor, indices
                )
            else:
                _verify_columns_python(
                    source_fd, destination_fd, plan.column_tensor, indices
                )
            print(
                f"PASS columns: {plan.column_tensor.name} "
                f"({plan.column_tensor.shape1:,})"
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
            raise SpikeError("bytes outside transformed MLP tensors differ")
        print(f"PASS unchanged bytes: sha256 {source_hash}")
    finally:
        os.close(destination_fd)
        os.close(source_fd)


def print_inspection(info: MgwInfo) -> None:
    plans = discover_mlp_plans(info)
    total_bytes = sum(
        tensor.byte_size for plan in plans for tensor in plan.tensors
    )
    print(f"path:             {info.path}")
    print(f"model bytes:      {info.size:,}")
    print(f"architecture:     {plans[0].family}")
    print(f"MLP layers:       {len(plans)}")
    print(f"transformed bytes:{total_bytes:>14,}")
    for plan in plans:
        print(
            f"  layer {plan.layer}: intermediate={plan.intermediate_dim:,}, "
            f"hidden={plan.hidden_dim:,}"
        )
        for tensor in plan.row_tensors:
            print(f"    rows:    {tensor.name} [{tensor.shape0}, {tensor.shape1}]")
        tensor = plan.column_tensor
        print(f"    columns: {tensor.name} [{tensor.shape0}, {tensor.shape1}]")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect = subparsers.add_parser("inspect", help="inspect recognized MLPs")
    inspect.add_argument("mgw", type=Path)

    convert = subparsers.add_parser(
        "convert", help="permute coordinated MLP rows and columns"
    )
    convert.add_argument("--input", type=Path, required=True)
    convert.add_argument("--output", type=Path, required=True)
    convert_map = convert.add_mutually_exclusive_group(required=True)
    convert_map.add_argument("--key-file", type=Path)
    convert_map.add_argument(
        "--permutation-file",
        type=Path,
        help="explicit int-llm-mlp-order-v1 JSON file",
    )
    convert.add_argument(
        "--inverse", action="store_true", help="restore original neuron order"
    )

    verify = subparsers.add_parser(
        "verify", help="verify transformed MLP tensors and unchanged bytes"
    )
    verify.add_argument("--input", type=Path, required=True)
    verify.add_argument("--output", type=Path, required=True)
    verify_map = verify.add_mutually_exclusive_group(required=True)
    verify_map.add_argument("--key-file", type=Path)
    verify_map.add_argument(
        "--permutation-file",
        type=Path,
        help="explicit int-llm-mlp-order-v1 JSON file",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "inspect":
        print_inspection(parse_mgw(args.mgw))
    elif args.command == "convert":
        convert_mlp(
            args.input,
            args.output,
            args.key_file,
            permutation_path=args.permutation_file,
            inverse=args.inverse,
        )
    elif args.command == "verify":
        verify_mlp(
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
