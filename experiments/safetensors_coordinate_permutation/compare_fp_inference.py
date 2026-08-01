#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

"""Compare original and all-axis-permuted Hugging Face model logits.

This harness deliberately reports floating-point drift instead of requiring
bit identity. Token IDs are mapped at input and the physical output vocabulary
is mapped back before comparison.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from token_permutation import load_map  # noqa: E402


def _sequences(vocab_size: int) -> list[list[int]]:
    raw = [
        [1, 450, 29871, 1234, 13, 2, 42, 999, 17, 2048, 7, 319, 8888, 3, 4, 5],
        [1, 15043, 590, 1024, 278, 408, 338, 263, 2319, 292, 29973, 13, 2, 1, 13, 2],
        [1, 13, 13, 29961, 29962, 29963, 320, 321, 322, 4000, 4001, 4002, 2, 2, 1, 0],
    ]
    return [[token % vocab_size for token in row] for row in raw]


def _load_original(torch, transformers, model_dir: Path):
    return transformers.AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval()


def _load_permuted(torch, transformers, path: Path):
    if not path.is_dir():
        raise RuntimeError(
            "--permuted must be a Hugging Face model directory containing "
            "config.json and model.safetensors"
        )
    return transformers.AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval()


def _forward(torch, model, input_ids):
    started = time.monotonic()
    with torch.inference_mode():
        logits = model(input_ids=input_ids, use_cache=False).logits.float().cpu()
    return logits, time.monotonic() - started


def compare(
    original_path: Path,
    permuted_path: Path,
    map_path: Path,
    threads: int,
) -> dict[str, object]:
    try:
        import torch
        import transformers
    except ImportError as exc:
        raise RuntimeError(
            "compare_fp_inference.py requires torch, transformers, and safetensors"
        ) from exc

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    token_map = load_map(map_path)
    sequences = _sequences(token_map.vocab_size)
    original_ids = torch.tensor(sequences, dtype=torch.long)
    old_to_new = torch.tensor(token_map.old_to_new, dtype=torch.long)
    physical_ids = old_to_new[original_ids]

    model_dir = original_path.parent
    load_started = time.monotonic()
    original = _load_original(torch, transformers, model_dir)
    original_load_seconds = time.monotonic() - load_started
    original_logits, original_forward_seconds = _forward(
        torch, original, original_ids
    )
    del original
    gc.collect()

    load_started = time.monotonic()
    permuted = _load_permuted(torch, transformers, permuted_path)
    permuted_load_seconds = time.monotonic() - load_started
    physical_logits, permuted_forward_seconds = _forward(
        torch, permuted, physical_ids
    )
    del permuted
    gc.collect()

    canonical_logits = physical_logits.index_select(-1, old_to_new)
    difference = canonical_logits - original_logits
    absolute = difference.abs()
    denominator = original_logits.abs().clamp_min(1e-6)
    relative = absolute / denominator
    original_top1 = original_logits.argmax(dim=-1)
    canonical_top1 = canonical_logits.argmax(dim=-1)
    top1_equal = original_top1.eq(canonical_top1)
    original_top5 = original_logits.topk(5, dim=-1).indices
    canonical_top5 = canonical_logits.topk(5, dim=-1).indices
    top5_overlap = []
    for expected, actual in zip(
        original_top5.reshape(-1, 5), canonical_top5.reshape(-1, 5)
    ):
        top5_overlap.append(len(set(expected.tolist()) & set(actual.tolist())))

    top1_bytes = original_top1.numpy().tobytes()
    result = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "threads": threads,
        "dtype": "BF16 weights, FP32 reported logits",
        "shape": list(original_logits.shape),
        "values": original_logits.numel(),
        "exact_values": int(difference.eq(0).sum().item()),
        "max_abs": float(absolute.max().item()),
        "mean_abs": float(absolute.mean().item()),
        "rms_abs": float(math.sqrt(float(difference.square().mean().item()))),
        "max_relative_over_abs_1e_6": float(relative.max().item()),
        "top1_matches": int(top1_equal.sum().item()),
        "top1_total": top1_equal.numel(),
        "top5_overlap_min": min(top5_overlap),
        "top5_overlap_mean": sum(top5_overlap) / len(top5_overlap),
        "original_top1_sha256": hashlib.sha256(top1_bytes).hexdigest(),
        "original_load_seconds": original_load_seconds,
        "permuted_load_seconds": permuted_load_seconds,
        "original_forward_seconds": original_forward_seconds,
        "permuted_forward_seconds": permuted_forward_seconds,
    }
    if not torch.isfinite(original_logits).all() or not torch.isfinite(
        canonical_logits
    ).all():
        raise RuntimeError("non-finite logits encountered")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--permuted", type=Path, required=True)
    parser.add_argument("--map", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.threads <= 0:
        raise SystemExit("--threads must be positive")
    print(
        json.dumps(
            compare(
                args.original,
                args.permuted,
                args.map,
                args.threads,
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
