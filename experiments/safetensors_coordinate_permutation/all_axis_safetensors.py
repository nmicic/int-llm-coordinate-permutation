#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

"""Permute all learned Llama axes directly in a single SafeTensors file.

Stored scalar elements are moved as opaque bytes. BF16/F16/F32 values are not
decoded, converted, rounded, or quantized. The four independent maps cover
vocabulary rows, MLP intermediate neurons, GQA attention heads, and the global
residual basis.

Checkpoint conversion and inverse conversion are byte-exact. Floating-point
inference is mathematically equivalent, but internal column permutations can
change reduction order and therefore need not produce bit-identical FP logits.
This is exploratory layout tooling, not encryption.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import safetensors_permutation as st  # noqa: E402
from experiments.attention_head_permutation import (  # noqa: E402
    attention_permutation as ap,
)
from experiments.hidden_channel_permutation import (  # noqa: E402
    hidden_permutation as hp,
)
from experiments.mlp_neuron_permutation import (  # noqa: E402
    mlp_permutation as mp,
)
from token_permutation import (  # noqa: E402
    COPY_CHUNK,
    SpikeError,
    complement_spans,
    copy_file,
    hash_equal_regions,
    load_map,
    pwrite_all,
)

try:
    import numpy as np
except ImportError:  # Small fixtures retain a dependency-free fallback.
    np = None


@dataclass(frozen=True)
class LlamaConfig:
    hidden_dim: int
    intermediate_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    num_layers: int
    vocab_size: int
    rope_theta: float
    tie_word_embeddings: bool

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def attention(self) -> ap.AttentionConfig:
        return ap.AttentionConfig(
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            num_layers=self.num_layers,
            rope_theta=int(self.rope_theta),
        )


@dataclass(frozen=True)
class TensorPlan:
    info: st.SafetensorsInfo
    config: LlamaConfig
    tensors: tuple[st.SafeTensor, ...]
    by_name: dict[str, st.SafeTensor]
    hidden_columns: tuple[st.SafeTensor, ...]
    hidden_rows: tuple[st.SafeTensor, ...]
    hidden_vectors: tuple[st.SafeTensor, ...]


@dataclass(frozen=True)
class AxisAssignments:
    rows: dict[str, tuple[int, ...]]
    columns: dict[str, tuple[int, ...]]
    vectors: dict[str, tuple[int, ...]]


def _required_int(raw: dict[str, object], name: str) -> int:
    value = raw.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SpikeError(f"config field {name!r} must be a positive integer")
    return value


def load_llama_config(path: Path) -> LlamaConfig:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SpikeError(f"{path}: invalid model config: {exc}") from exc
    if not isinstance(raw, dict):
        raise SpikeError(f"{path}: model config is not an object")
    if raw.get("model_type") != "llama":
        raise SpikeError(
            f"{path}: only model_type='llama' is supported by this spike"
        )

    hidden = _required_int(raw, "hidden_size")
    heads = _required_int(raw, "num_attention_heads")
    kv_value = raw.get("num_key_value_heads", heads)
    if isinstance(kv_value, bool) or not isinstance(kv_value, int) or kv_value <= 0:
        raise SpikeError("config field 'num_key_value_heads' must be positive")
    head_value = raw.get("head_dim")
    if head_value is None:
        if hidden % heads:
            raise SpikeError("hidden_size is not divisible by num_attention_heads")
        head_dim = hidden // heads
    elif (
        isinstance(head_value, bool)
        or not isinstance(head_value, int)
        or head_value <= 0
    ):
        raise SpikeError("config field 'head_dim' must be a positive integer")
    else:
        head_dim = head_value

    if hidden != heads * head_dim:
        raise SpikeError("hidden_size does not equal num_attention_heads * head_dim")
    if heads % kv_value:
        raise SpikeError("num_attention_heads is not divisible by num_key_value_heads")
    tie = raw.get("tie_word_embeddings", False)
    if not isinstance(tie, bool):
        raise SpikeError("config field 'tie_word_embeddings' must be boolean")
    rope = raw.get("rope_theta", 10000.0)
    if (
        isinstance(rope, bool)
        or not isinstance(rope, (int, float))
        or not math.isfinite(float(rope))
        or float(rope) <= 0
    ):
        raise SpikeError("config field 'rope_theta' must be positive and finite")

    return LlamaConfig(
        hidden_dim=hidden,
        intermediate_dim=_required_int(raw, "intermediate_size"),
        num_heads=heads,
        num_kv_heads=kv_value,
        head_dim=head_dim,
        num_layers=_required_int(raw, "num_hidden_layers"),
        vocab_size=_required_int(raw, "vocab_size"),
        rope_theta=float(rope),
        tie_word_embeddings=tie,
    )


def _require_tensor(
    by_name: dict[str, st.SafeTensor],
    name: str,
    shape: tuple[int, ...],
) -> st.SafeTensor:
    tensor = by_name.get(name)
    if tensor is None:
        raise SpikeError(f"missing required tensor {name!r}")
    if tensor.shape != shape:
        raise SpikeError(
            f"{name!r} has shape {list(tensor.shape)}; expected {list(shape)}"
        )
    if tensor.num_elements <= 0:
        raise SpikeError(f"{name!r} is empty")
    return tensor


def discover_plan(
    info: st.SafetensorsInfo,
    config: LlamaConfig,
) -> TensorPlan:
    by_name = {tensor.name: tensor for tensor in info.tensors}
    if len(by_name) != len(info.tensors):
        raise SpikeError(f"{info.path}: duplicate tensor names")

    expected: list[st.SafeTensor] = []
    hidden_columns: list[st.SafeTensor] = []
    hidden_rows: list[st.SafeTensor] = []
    hidden_vectors: list[st.SafeTensor] = []

    embedding = _require_tensor(
        by_name,
        "model.embed_tokens.weight",
        (config.vocab_size, config.hidden_dim),
    )
    expected.append(embedding)
    hidden_columns.append(embedding)

    final_norm = _require_tensor(
        by_name, "model.norm.weight", (config.hidden_dim,)
    )
    expected.append(final_norm)
    hidden_vectors.append(final_norm)

    if config.tie_word_embeddings:
        if "lm_head.weight" in by_name:
            raise SpikeError(
                "config declares tied embeddings but stores lm_head.weight; "
                "refusing an ambiguous all-weight claim"
            )
    else:
        lm_head = _require_tensor(
            by_name,
            "lm_head.weight",
            (config.vocab_size, config.hidden_dim),
        )
        expected.append(lm_head)
        hidden_columns.append(lm_head)

    for layer in range(config.num_layers):
        prefix = f"model.layers.{layer}"
        input_norm = _require_tensor(
            by_name,
            f"{prefix}.input_layernorm.weight",
            (config.hidden_dim,),
        )
        post_norm = _require_tensor(
            by_name,
            f"{prefix}.post_attention_layernorm.weight",
            (config.hidden_dim,),
        )
        q = _require_tensor(
            by_name,
            f"{prefix}.self_attn.q_proj.weight",
            (config.hidden_dim, config.hidden_dim),
        )
        k = _require_tensor(
            by_name,
            f"{prefix}.self_attn.k_proj.weight",
            (config.kv_dim, config.hidden_dim),
        )
        v = _require_tensor(
            by_name,
            f"{prefix}.self_attn.v_proj.weight",
            (config.kv_dim, config.hidden_dim),
        )
        o = _require_tensor(
            by_name,
            f"{prefix}.self_attn.o_proj.weight",
            (config.hidden_dim, config.hidden_dim),
        )
        gate = _require_tensor(
            by_name,
            f"{prefix}.mlp.gate_proj.weight",
            (config.intermediate_dim, config.hidden_dim),
        )
        up = _require_tensor(
            by_name,
            f"{prefix}.mlp.up_proj.weight",
            (config.intermediate_dim, config.hidden_dim),
        )
        down = _require_tensor(
            by_name,
            f"{prefix}.mlp.down_proj.weight",
            (config.hidden_dim, config.intermediate_dim),
        )
        layer_tensors = (
            input_norm,
            q,
            k,
            v,
            o,
            post_norm,
            gate,
            up,
            down,
        )
        expected.extend(layer_tensors)
        hidden_columns.extend((q, k, v, gate, up))
        hidden_rows.extend((o, down))
        hidden_vectors.extend((input_norm, post_norm))

    expected_names = {tensor.name for tensor in expected}
    unexpected = set(by_name) - expected_names
    if unexpected:
        raise SpikeError(
            "unclassified tensors prevent an all-learned-weight claim: "
            f"{sorted(unexpected)}"
        )
    if expected_names != set(by_name):
        raise AssertionError("internal tensor classification mismatch")

    return TensorPlan(
        info=info,
        config=config,
        tensors=tuple(info.tensors),
        by_name=by_name,
        hidden_columns=tuple(hidden_columns),
        hidden_rows=tuple(hidden_rows),
        hidden_vectors=tuple(hidden_vectors),
    )


def _assign(
    assignments: dict[str, tuple[int, ...]],
    tensor: st.SafeTensor,
    indices: tuple[int, ...],
    axis: str,
) -> None:
    if tensor.name in assignments:
        raise SpikeError(f"{tensor.name}: duplicate {axis}-axis assignment")
    assignments[tensor.name] = indices


def build_assignments(
    plan: TensorPlan,
    map_path: Path,
    mlp_key_path: Path,
    attention_key_path: Path,
    hidden_key_path: Path,
    *,
    inverse: bool,
) -> AxisAssignments:
    config = plan.config
    token_map = load_map(map_path)
    if token_map.vocab_size != config.vocab_size:
        raise SpikeError("token-map vocabulary does not match model config")
    mlp_key = mlp_key_path.read_bytes()
    attention_key = attention_key_path.read_bytes()
    hidden_key = hidden_key_path.read_bytes()
    if not mlp_key or not attention_key or not hidden_key:
        raise SpikeError("one or more coordinate key files are empty")

    rows: dict[str, tuple[int, ...]] = {}
    columns: dict[str, tuple[int, ...]] = {}
    vectors: dict[str, tuple[int, ...]] = {}
    vocabulary_indices = token_map.old_to_new if inverse else token_map.new_to_old
    _assign(rows, plan.by_name["model.embed_tokens.weight"], vocabulary_indices, "row")
    if not config.tie_word_embeddings:
        _assign(rows, plan.by_name["lm_head.weight"], vocabulary_indices, "row")

    for layer in range(config.num_layers):
        prefix = f"model.layers.{layer}.mlp"
        gate = plan.by_name[f"{prefix}.gate_proj.weight"]
        up = plan.by_name[f"{prefix}.up_proj.weight"]
        down = plan.by_name[f"{prefix}.down_proj.weight"]
        mlp_plan = mp.MlpPlan(
            "llama",
            layer,
            config.intermediate_dim,
            config.hidden_dim,
            (gate, up),
            down,
        )
        indices = mp.source_indices(mp.derive_layer_map(mlp_key, mlp_plan), inverse)
        _assign(rows, gate, indices, "row")
        _assign(rows, up, indices, "row")
        _assign(columns, down, indices, "column")

    attention_config = config.attention
    for layer in range(config.num_layers):
        prefix = f"model.layers.{layer}.self_attn"
        q = plan.by_name[f"{prefix}.q_proj.weight"]
        k = plan.by_name[f"{prefix}.k_proj.weight"]
        v = plan.by_name[f"{prefix}.v_proj.weight"]
        o = plan.by_name[f"{prefix}.o_proj.weight"]
        attention_plan = ap.AttentionPlan(
            "llama", layer, attention_config, q, k, v, o
        )
        maps = ap.derive_head_maps(attention_key, attention_plan)
        q_indices = ap.expanded_source_indices(
            maps.q_old_to_new, config.head_dim, inverse
        )
        kv_indices = ap.expanded_source_indices(
            maps.kv_old_to_new, config.head_dim, inverse
        )
        _assign(rows, q, q_indices, "row")
        _assign(rows, k, kv_indices, "row")
        _assign(rows, v, kv_indices, "row")
        _assign(columns, o, q_indices, "column")

    hidden_plan = hp.HiddenPlan(
        family="llama",
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        column_tensors=plan.hidden_columns,
        row_tensors=plan.hidden_rows,
        vector_tensors=plan.hidden_vectors,
    )
    hidden_map = hp.derive_hidden_map(hidden_key, hidden_plan)
    hidden_indices = hp.source_indices(hidden_map, inverse)
    for tensor in plan.hidden_columns:
        _assign(columns, tensor, hidden_indices, "column")
    for tensor in plan.hidden_rows:
        _assign(rows, tensor, hidden_indices, "row")
    for tensor in plan.hidden_vectors:
        _assign(vectors, tensor, hidden_indices, "vector")

    covered = set(rows) | set(columns) | set(vectors)
    expected = {tensor.name for tensor in plan.tensors}
    if covered != expected:
        raise SpikeError(
            f"axis coverage mismatch; missing={sorted(expected - covered)}, "
            f"extra={sorted(covered - expected)}"
        )
    return AxisAssignments(rows, columns, vectors)


def _identity(size: int) -> tuple[int, ...]:
    return tuple(range(size))


def _raw_numpy(path: Path, tensor: st.SafeTensor, mode: str):
    if np is None:
        raise AssertionError("NumPy is unavailable")
    return np.memmap(
        path,
        dtype=np.dtype(f"V{tensor.element_bytes}"),
        mode=mode,
        offset=tensor.data_offset,
        shape=tensor.shape,
        order="C",
    )


def _chunk_rows(tensor: st.SafeTensor) -> int:
    return max(1, COPY_CHUNK // tensor.row_bytes)


def _transform_matrix_numpy(
    source: Path,
    destination: Path,
    tensor: st.SafeTensor,
    row_indices: tuple[int, ...],
    column_indices: tuple[int, ...],
) -> None:
    src = _raw_numpy(source, tensor, "r")
    dst = _raw_numpy(destination, tensor, "r+")
    rows = np.asarray(row_indices, dtype=np.intp)
    columns = np.asarray(column_indices, dtype=np.intp)
    for begin in range(0, tensor.shape0, _chunk_rows(tensor)):
        end = min(begin + _chunk_rows(tensor), tensor.shape0)
        dst[begin:end, :] = src[np.ix_(rows[begin:end], columns)]
    dst.flush()
    del dst
    del src


def _transform_matrix_python(
    source_fd: int,
    destination_fd: int,
    tensor: st.SafeTensor,
    row_indices: tuple[int, ...],
    column_indices: tuple[int, ...],
) -> None:
    element_bytes = tensor.element_bytes
    identity_columns = column_indices == _identity(tensor.shape1)
    for destination_row, source_row in enumerate(row_indices):
        source_data = os.pread(
            source_fd,
            tensor.row_bytes,
            tensor.data_offset + source_row * tensor.row_bytes,
        )
        if len(source_data) != tensor.row_bytes:
            raise SpikeError(f"short matrix read in {tensor.name}")
        if identity_columns:
            destination_data = source_data
        else:
            reordered = bytearray(tensor.row_bytes)
            for destination_column, source_column in enumerate(column_indices):
                source_begin = source_column * element_bytes
                destination_begin = destination_column * element_bytes
                reordered[destination_begin : destination_begin + element_bytes] = (
                    source_data[source_begin : source_begin + element_bytes]
                )
            destination_data = reordered
        pwrite_all(
            destination_fd,
            destination_data,
            tensor.data_offset + destination_row * tensor.row_bytes,
        )


def _transform_vector(
    source_fd: int,
    destination_fd: int,
    tensor: st.SafeTensor,
    indices: tuple[int, ...],
) -> None:
    source_data = os.pread(source_fd, tensor.byte_size, tensor.data_offset)
    if len(source_data) != tensor.byte_size:
        raise SpikeError(f"short vector read in {tensor.name}")
    destination_data = bytearray(tensor.byte_size)
    width = tensor.element_bytes
    for destination, source in enumerate(indices):
        destination_data[destination * width : (destination + 1) * width] = (
            source_data[source * width : (source + 1) * width]
        )
    pwrite_all(destination_fd, destination_data, tensor.data_offset)


def convert_all_axes(
    source: Path,
    destination: Path,
    config_path: Path,
    map_path: Path,
    mlp_key_path: Path,
    attention_key_path: Path,
    hidden_key_path: Path,
    *,
    inverse: bool = False,
) -> None:
    info = st.parse_safetensors(source)
    config = load_llama_config(config_path)
    plan = discover_plan(info, config)
    assignments = build_assignments(
        plan,
        map_path,
        mlp_key_path,
        attention_key_path,
        hidden_key_path,
        inverse=inverse,
    )
    if destination.exists():
        raise SpikeError(f"refusing to overwrite existing output: {destination}")
    if source.resolve() == destination.resolve():
        raise SpikeError("source and destination must differ")
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists():
        raise SpikeError(
            f"partial output already exists: {partial}; inspect/remove it explicitly"
        )

    print(f"source:       {source}")
    print(f"destination:  {destination}")
    print(f"file bytes:   {info.size:,}")
    print(f"tensors:      {len(plan.tensors):,}/{len(info.tensors):,}")
    print(f"operation:    {'restore all axes' if inverse else 'permute all axes'}")
    print("scalar bytes: moved without dtype conversion")
    try:
        copy_file(source, partial)
        source_fd = -1
        destination_fd = -1
        try:
            source_fd = os.open(source, os.O_RDONLY)
            destination_fd = os.open(partial, os.O_RDWR)
            for tensor in plan.tensors:
                started = time.monotonic()
                if tensor.ndims == 1:
                    indices = assignments.vectors[tensor.name]
                    _transform_vector(
                        source_fd, destination_fd, tensor, indices
                    )
                    label = "vector"
                elif tensor.ndims == 2:
                    row_indices = assignments.rows.get(
                        tensor.name, _identity(tensor.shape0)
                    )
                    column_indices = assignments.columns.get(
                        tensor.name, _identity(tensor.shape1)
                    )
                    if np is None:
                        _transform_matrix_python(
                            source_fd,
                            destination_fd,
                            tensor,
                            row_indices,
                            column_indices,
                        )
                        implementation = "python"
                    else:
                        _transform_matrix_numpy(
                            source,
                            partial,
                            tensor,
                            row_indices,
                            column_indices,
                        )
                        implementation = "numpy"
                    row_label = "P" if tensor.name in assignments.rows else "I"
                    column_label = (
                        "P" if tensor.name in assignments.columns else "I"
                    )
                    label = f"matrix {row_label}x{column_label}, {implementation}"
                else:
                    raise SpikeError(
                        f"{tensor.name}: expected a vector or matrix"
                    )
                elapsed = time.monotonic() - started
                rate = tensor.byte_size / max(elapsed, 1e-9) / (1024**2)
                print(
                    f"  {tensor.name}: {label}, {tensor.dtype}, "
                    f"{tensor.byte_size:,} bytes ({rate:.1f} MiB/s)"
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


def _verify_matrix_numpy(
    source: Path,
    destination: Path,
    tensor: st.SafeTensor,
    row_indices: tuple[int, ...],
    column_indices: tuple[int, ...],
) -> None:
    src = _raw_numpy(source, tensor, "r")
    dst = _raw_numpy(destination, tensor, "r")
    rows = np.asarray(row_indices, dtype=np.intp)
    columns = np.asarray(column_indices, dtype=np.intp)
    for begin in range(0, tensor.shape0, _chunk_rows(tensor)):
        end = min(begin + _chunk_rows(tensor), tensor.shape0)
        expected = src[np.ix_(rows[begin:end], columns)]
        if not np.array_equal(dst[begin:end, :], expected):
            raise SpikeError(f"{tensor.name}: prescribed axes differ")
    del dst
    del src


def _verify_matrix_python(
    source_fd: int,
    destination_fd: int,
    tensor: st.SafeTensor,
    row_indices: tuple[int, ...],
    column_indices: tuple[int, ...],
) -> None:
    width = tensor.element_bytes
    for destination_row, source_row in enumerate(row_indices):
        source_data = os.pread(
            source_fd,
            tensor.row_bytes,
            tensor.data_offset + source_row * tensor.row_bytes,
        )
        destination_data = os.pread(
            destination_fd,
            tensor.row_bytes,
            tensor.data_offset + destination_row * tensor.row_bytes,
        )
        if len(source_data) != tensor.row_bytes or len(destination_data) != tensor.row_bytes:
            raise SpikeError(f"short verification read in {tensor.name}")
        for destination_column, source_column in enumerate(column_indices):
            source_begin = source_column * width
            destination_begin = destination_column * width
            if (
                source_data[source_begin : source_begin + width]
                != destination_data[
                    destination_begin : destination_begin + width
                ]
            ):
                raise SpikeError(
                    f"{tensor.name}: mismatch at destination "
                    f"{destination_row}/{destination_column}"
                )


def _verify_vector(
    source_fd: int,
    destination_fd: int,
    tensor: st.SafeTensor,
    indices: tuple[int, ...],
) -> None:
    source_data = os.pread(source_fd, tensor.byte_size, tensor.data_offset)
    destination_data = os.pread(
        destination_fd, tensor.byte_size, tensor.data_offset
    )
    width = tensor.element_bytes
    if len(source_data) != tensor.byte_size or len(destination_data) != tensor.byte_size:
        raise SpikeError(f"short vector verification read in {tensor.name}")
    for destination, source in enumerate(indices):
        if (
            source_data[source * width : (source + 1) * width]
            != destination_data[
                destination * width : (destination + 1) * width
            ]
        ):
            raise SpikeError(f"{tensor.name}: vector permutation differs")


def verify_all_axes(
    source: Path,
    destination: Path,
    config_path: Path,
    map_path: Path,
    mlp_key_path: Path,
    attention_key_path: Path,
    hidden_key_path: Path,
) -> None:
    source_info = st.parse_safetensors(source)
    destination_info = st.parse_safetensors(destination)
    if source_info.size != destination_info.size:
        raise SpikeError("source/destination size mismatch")
    if (
        source_info.header_bytes != destination_info.header_bytes
        or source_info.data_offset != destination_info.data_offset
        or source_info.tensors != destination_info.tensors
    ):
        raise SpikeError("source/destination SafeTensors metadata differs")
    config = load_llama_config(config_path)
    plan = discover_plan(source_info, config)
    assignments = build_assignments(
        plan,
        map_path,
        mlp_key_path,
        attention_key_path,
        hidden_key_path,
        inverse=False,
    )

    weight_bytes = sum(tensor.byte_size for tensor in plan.tensors)
    print(f"source:                 {source}")
    print(f"destination:            {destination}")
    print(f"file bytes:             {source_info.size:,}")
    print(f"transformed tensors:    {len(plan.tensors):,}")
    print(f"learned-weight bytes:   {weight_bytes:,}")
    print(f"non-weight/header bytes:{source_info.size - weight_bytes:>13,}")
    print(f"file coverage:          {100.0 * weight_bytes / source_info.size:.6f}%")

    source_fd = os.open(source, os.O_RDONLY)
    destination_fd = os.open(destination, os.O_RDONLY)
    non_fixed_bytes = 0
    try:
        for tensor in plan.tensors:
            if tensor.ndims == 1:
                indices = assignments.vectors[tensor.name]
                _verify_vector(source_fd, destination_fd, tensor, indices)
                fixed = sum(i == source for i, source in enumerate(indices))
                non_fixed_bytes += (tensor.shape0 - fixed) * tensor.element_bytes
                print(f"PASS vector axis: {tensor.name} ({tensor.dtype})")
                continue

            row_indices = assignments.rows.get(
                tensor.name, _identity(tensor.shape0)
            )
            column_indices = assignments.columns.get(
                tensor.name, _identity(tensor.shape1)
            )
            if np is None:
                _verify_matrix_python(
                    source_fd,
                    destination_fd,
                    tensor,
                    row_indices,
                    column_indices,
                )
            else:
                _verify_matrix_numpy(
                    source,
                    destination,
                    tensor,
                    row_indices,
                    column_indices,
                )
            fixed_rows = sum(i == source for i, source in enumerate(row_indices))
            fixed_columns = sum(
                i == source for i, source in enumerate(column_indices)
            )
            non_fixed_bytes += (
                tensor.num_elements - fixed_rows * fixed_columns
            ) * tensor.element_bytes
            row_label = "P" if tensor.name in assignments.rows else "I"
            column_label = "P" if tensor.name in assignments.columns else "I"
            print(
                f"PASS matrix axes: {tensor.name} "
                f"({row_label}x{column_label}, {tensor.dtype})"
            )

        unchanged = complement_spans(
            source_info.size,
            ((tensor.data_offset, tensor.byte_size) for tensor in plan.tensors),
        )
        source_hash, destination_hash = hash_equal_regions(
            source_fd, destination_fd, unchanged
        )
        if source_hash != destination_hash:
            raise SpikeError("bytes outside learned tensors differ")
        print(f"PASS non-weight bytes: sha256 {source_hash}")
        print(
            f"non-fixed-axis scope:  {non_fixed_bytes:,} bytes "
            f"({100.0 * non_fixed_bytes / source_info.size:.6f}%)"
        )
    finally:
        os.close(destination_fd)
        os.close(source_fd)


def print_inspection(path: Path, config_path: Path) -> None:
    info = st.parse_safetensors(path)
    plan = discover_plan(info, load_llama_config(config_path))
    weight_bytes = sum(tensor.byte_size for tensor in plan.tensors)
    dtypes: dict[str, int] = {}
    for tensor in plan.tensors:
        dtypes[tensor.dtype] = dtypes.get(tensor.dtype, 0) + 1
    print(f"path:                 {path}")
    print(f"file bytes:           {info.size:,}")
    print(f"header bytes:         {info.data_offset:,}")
    print(f"learned tensors:      {len(plan.tensors):,}")
    print(f"learned-weight bytes: {weight_bytes:,}")
    print(f"layers:               {plan.config.num_layers:,}")
    print(f"hidden dimension:     {plan.config.hidden_dim:,}")
    print(f"intermediate:         {plan.config.intermediate_dim:,}")
    print(
        f"attention:            {plan.config.num_heads} Q / "
        f"{plan.config.num_kv_heads} KV, head dim {plan.config.head_dim}"
    )
    print(f"dtypes:               {dtypes}")


def _add_coordinate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--mlp-key-file", type=Path, required=True)
    parser.add_argument("--attention-key-file", type=Path, required=True)
    parser.add_argument("--hidden-key-file", type=Path, required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect = subparsers.add_parser("inspect", help="classify all learned axes")
    inspect.add_argument("safetensors", type=Path)
    inspect.add_argument("--config", type=Path, required=True)

    convert = subparsers.add_parser(
        "convert", help="permute all four coordinate families"
    )
    convert.add_argument("--input", type=Path, required=True)
    convert.add_argument("--output", type=Path, required=True)
    _add_coordinate_arguments(convert)
    convert.add_argument("--inverse", action="store_true")

    verify = subparsers.add_parser(
        "verify", help="compare every prescribed axis directly"
    )
    verify.add_argument("--input", type=Path, required=True)
    verify.add_argument("--output", type=Path, required=True)
    _add_coordinate_arguments(verify)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "inspect":
        print_inspection(args.safetensors, args.config)
    elif args.command == "convert":
        convert_all_axes(
            args.input,
            args.output,
            args.config,
            args.map,
            args.mlp_key_file,
            args.attention_key_file,
            args.hidden_key_file,
            inverse=args.inverse,
        )
    elif args.command == "verify":
        verify_all_axes(
            args.input,
            args.output,
            args.config,
            args.map,
            args.mlp_key_file,
            args.attention_key_file,
            args.hidden_key_file,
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
