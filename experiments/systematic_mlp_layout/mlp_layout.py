#!/usr/bin/env python3
# Copyright 2026 Nenad Mićić
# SPDX-License-Identifier: Apache-2.0

"""Derive deterministic MLP-neuron orders from exact MGW weight profiles.

This is a small-model layout spike.  It does not create parameter sparsity.
It changes only which complete neuron profiles are adjacent in physical order:

* original: retain the checkpoint order;
* smooth: heuristically minimize adjacent-profile L1 distance;
* spread: heuristically maximize adjacent-profile L1 distance;
* random: use a reproducible seeded permutation.

The resulting int-llm-mlp-order-v1 file is consumed by the existing MLP
converter, which moves input-projection rows and output-projection columns
together and can therefore preserve the exact model function.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.mlp_neuron_permutation import mlp_permutation as mp  # noqa: E402
from token_permutation import COPY_CHUNK, SpikeError, generate_map, parse_mgw  # noqa: E402


STRATEGIES = ("original", "smooth", "spread", "random")
ALGORITHM = "greedy-all-starts-plus-deterministic-2opt-v1"
METRIC_NAME = "adjacent-neuron-weight-profile-l1"
RANDOM_DOMAIN = b"int-llm-systematic-mlp-layout-random-v1\0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        while chunk := file_obj.read(COPY_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def read_matrix(path: Path, tensor: object) -> tuple[tuple[int, ...], ...]:
    # Tensor is kept structural here so this spike remains decoupled from the
    # root parser's concrete dataclass name.
    rows = int(getattr(tensor, "shape0"))
    columns = int(getattr(tensor, "shape1"))
    count = rows * columns
    with path.open("rb") as file_obj:
        file_obj.seek(int(getattr(tensor, "data_offset")))
        raw = file_obj.read(count * 8)
    if len(raw) != count * 8:
        raise SpikeError(f"short matrix read for {getattr(tensor, 'name')}")
    values = struct.unpack(f"<{count}q", raw)
    return tuple(
        tuple(values[row * columns : (row + 1) * columns])
        for row in range(rows)
    )


def neuron_profiles(source: Path, plan: mp.MlpPlan) -> tuple[tuple[int, ...], ...]:
    profiles: list[list[int]] = [
        [] for _ in range(plan.intermediate_dim)
    ]
    for tensor in plan.row_tensors:
        matrix = read_matrix(source, tensor)
        for neuron, row in enumerate(matrix):
            profiles[neuron].extend(row)

    output_matrix = read_matrix(source, plan.column_tensor)
    for row in output_matrix:
        for neuron, value in enumerate(row):
            profiles[neuron].append(value)
    return tuple(tuple(profile) for profile in profiles)


def pairwise_l1(
    profiles: Sequence[Sequence[int]],
) -> tuple[tuple[int, ...], ...]:
    count = len(profiles)
    distances = [[0] * count for _ in range(count)]
    for left in range(count):
        for right in range(left + 1, count):
            distance = sum(
                abs(a - b) for a, b in zip(profiles[left], profiles[right])
            )
            distances[left][right] = distance
            distances[right][left] = distance
    return tuple(tuple(row) for row in distances)


def path_score(path: Sequence[int], distances: Sequence[Sequence[int]]) -> int:
    return sum(
        distances[left][right]
        for left, right in zip(path, path[1:])
    )


def canonical_path(path: Sequence[int]) -> tuple[int, ...]:
    forward = tuple(path)
    reverse = tuple(reversed(path))
    return min(forward, reverse)


def greedy_candidates(
    distances: Sequence[Sequence[int]], *, maximize: bool
) -> tuple[int, ...]:
    count = len(distances)
    identity = tuple(range(count))
    best = canonical_path(identity)
    best_score = path_score(best, distances)

    for start in range(count):
        remaining = set(range(count))
        remaining.remove(start)
        candidate = [start]
        while remaining:
            current = candidate[-1]
            if maximize:
                next_item = min(
                    remaining,
                    key=lambda item: (-distances[current][item], item),
                )
            else:
                next_item = min(
                    remaining,
                    key=lambda item: (distances[current][item], item),
                )
            candidate.append(next_item)
            remaining.remove(next_item)
        candidate_tuple = canonical_path(candidate)
        candidate_score = path_score(candidate_tuple, distances)
        is_better = (
            candidate_score > best_score
            if maximize
            else candidate_score < best_score
        )
        if is_better or (
            candidate_score == best_score and candidate_tuple < best
        ):
            best = candidate_tuple
            best_score = candidate_score
    return best


def improve_two_opt(
    path: Sequence[int],
    distances: Sequence[Sequence[int]],
    *,
    maximize: bool,
) -> tuple[int, ...]:
    """Improve a free-ended symmetric path using exact boundary deltas."""

    result = list(path)
    count = len(result)
    while True:
        best_delta = 0
        best_move: tuple[int, int] | None = None
        for begin in range(count - 1):
            for end in range(begin + 1, count):
                before = 0
                after = 0
                if begin > 0:
                    before += distances[result[begin - 1]][result[begin]]
                    after += distances[result[begin - 1]][result[end]]
                if end + 1 < count:
                    before += distances[result[end]][result[end + 1]]
                    after += distances[result[begin]][result[end + 1]]
                delta = after - before
                improves = delta > best_delta if maximize else delta < best_delta
                if improves:
                    best_delta = delta
                    best_move = (begin, end)
        if best_move is None:
            return canonical_path(result)
        begin, end = best_move
        result[begin : end + 1] = reversed(result[begin : end + 1])


def derive_order(
    distances: Sequence[Sequence[int]],
    strategy: str,
    *,
    seed_material: bytes,
) -> tuple[int, ...]:
    count = len(distances)
    if strategy == "original":
        return tuple(range(count))
    if strategy == "random":
        return generate_map(count, seed_material).new_to_old
    maximize = strategy == "spread"
    initial = greedy_candidates(distances, maximize=maximize)
    return improve_two_opt(initial, distances, maximize=maximize)


def build_order_document(
    source: Path,
    strategy: str,
    *,
    seed: str,
    max_neurons: int,
) -> dict[str, object]:
    if strategy not in STRATEGIES:
        raise SpikeError(f"unsupported strategy {strategy!r}")
    info = parse_mgw(source)
    plans = mp.discover_mlp_plans(info)
    source_sha256 = sha256_file(source)
    layer_documents: list[dict[str, object]] = []
    score_documents: list[dict[str, object]] = []

    for plan in plans:
        if strategy in {"smooth", "spread"} and plan.intermediate_dim > max_neurons:
            raise SpikeError(
                f"layer {plan.layer} has {plan.intermediate_dim} neurons; "
                f"exact O(n^2) geometry is limited to {max_neurons}. "
                "Use a smaller model or raise --max-neurons deliberately."
            )
        profiles = neuron_profiles(source, plan)
        distances = pairwise_l1(profiles)
        seed_material = hashlib.sha256(
            RANDOM_DOMAIN
            + seed.encode("utf-8")
            + plan.family.encode("ascii")
            + plan.layer.to_bytes(4, "little")
            + source_sha256.encode("ascii")
        ).digest()
        order = derive_order(
            distances,
            strategy,
            seed_material=seed_material,
        )
        original_score = path_score(tuple(range(plan.intermediate_dim)), distances)
        selected_score = path_score(order, distances)
        layer_documents.append(
            {
                "family": plan.family,
                "layer": plan.layer,
                "intermediate_dim": plan.intermediate_dim,
                "new_to_old": list(order),
            }
        )
        score_documents.append(
            {
                "layer": plan.layer,
                "profile_width": len(profiles[0]),
                "original_score": str(original_score),
                "selected_score": str(selected_score),
                "selected_over_original": (
                    format(selected_score / original_score, ".12f")
                    if original_score
                    else "1.000000000000"
                ),
                "moved_neurons": sum(
                    new_id != old_id for new_id, old_id in enumerate(order)
                ),
            }
        )

    metadata: dict[str, object] = {
        "strategy": strategy,
        "metric": {
            "name": METRIC_NAME,
            "definition": (
                "For each neuron, concatenate every input-projection row and "
                "the matching output-projection column. Sum exact absolute "
                "Q16.48-integer differences between adjacent profiles."
            ),
            "arithmetic": "exact signed-int64 values accumulated as Python integers",
        },
        "optimizer": (
            ALGORITHM if strategy in {"smooth", "spread"} else "none"
        ),
        "objective": {
            "original": "retain physical order",
            "smooth": "heuristically minimize adjacent-profile distance",
            "spread": "heuristically maximize adjacent-profile distance",
            "random": "seeded Fisher-Yates permutation",
        }[strategy],
        "layer_scores": score_documents,
        "claim_boundary": (
            "This changes adjacency/local roughness only. It does not change "
            "the weight multiset, parameter count, matrix density, or GEMM work."
        ),
    }
    if strategy == "random":
        metadata["seed"] = seed

    return {
        "format": mp.MLP_ORDER_FORMAT,
        "source_sha256": source_sha256,
        "layers": layer_documents,
        "metadata": metadata,
    }


def write_json_exclusive(path: Path, document: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    if path.exists():
        raise SpikeError(f"refusing to overwrite existing output: {path}")
    if partial.exists():
        raise SpikeError(f"partial output already exists: {partial}")
    text = json.dumps(document, indent=2, sort_keys=True) + "\n"
    try:
        with partial.open("x", encoding="utf-8", newline="\n") as output:
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(partial, path)
    except BaseException:
        if partial.exists():
            partial.unlink()
        raise


def run_microgpt_oracle(models: dict[str, Path]) -> str:
    compiler = shutil.which(os.environ.get("CC", "cc"))
    if compiler is None:
        raise SpikeError("C compiler unavailable for --microgpt-oracle")
    source = (
        REPO_ROOT
        / "experiments"
        / "mlp_neuron_permutation"
        / "microgpt_logit_hash.c"
    )
    with tempfile.TemporaryDirectory() as directory:
        executable = Path(directory) / "microgpt_logit_hash"
        subprocess.run(
            [
                compiler,
                "-O2",
                "-fwrapv",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-function",
                "-Wno-unused-variable",
                "-std=c11",
                "-I",
                str(REPO_ROOT / "source"),
                "-DFP_MATH_WITH_STDIO",
                "-DFP_MATH_INT128_ALIASES",
                str(source),
                "-o",
                str(executable),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        outputs: dict[str, str] = {}
        for name, model in models.items():
            outputs[name] = subprocess.run(
                [str(executable), str(model)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
    baseline = outputs["original"]
    for name, output in outputs.items():
        if output != baseline:
            raise SpikeError(f"MicroGPT oracle differs for {name}")
    return baseline.strip()


def build_set(
    source: Path,
    output: Path,
    *,
    seed: str,
    max_neurons: int,
    microgpt_oracle: bool,
) -> None:
    if output.exists():
        raise SpikeError(f"refusing to overwrite existing output directory: {output}")
    partial = output.with_name(output.name + ".partial")
    if partial.exists():
        raise SpikeError(f"partial output directory already exists: {partial}")
    partial.mkdir(parents=True)
    models: dict[str, Path] = {}
    summary_variants: list[dict[str, object]] = []
    try:
        for strategy in STRATEGIES:
            variant_directory = partial / strategy
            variant_directory.mkdir()
            order_path = variant_directory / "mlp-order.json"
            model_path = variant_directory / "model.mgw"
            document = build_order_document(
                source,
                strategy,
                seed=seed,
                max_neurons=max_neurons,
            )
            write_json_exclusive(order_path, document)
            mp.convert_mlp(
                source,
                model_path,
                permutation_path=order_path,
            )
            mp.verify_mlp(
                source,
                model_path,
                permutation_path=order_path,
            )
            models[strategy] = model_path
            summary_variants.append(
                {
                    "name": strategy,
                    "model": f"{strategy}/model.mgw",
                    "model_sha256": sha256_file(model_path),
                    "order": f"{strategy}/mlp-order.json",
                    "layer_scores": document["metadata"]["layer_scores"],
                }
            )

        oracle_output = run_microgpt_oracle(models) if microgpt_oracle else None
        summary = {
            "format": "int-llm-mlp-layout-set-v1",
            "source": str(source),
            "source_sha256": sha256_file(source),
            "metric": METRIC_NAME,
            "variants": summary_variants,
            "microgpt_oracle": oracle_output,
            "claim_boundary": (
                "Smooth and spread refer to adjacent-neuron profile distance, "
                "not parameter density or measured runtime performance."
            ),
        }
        write_json_exclusive(partial / "summary.json", summary)
        os.replace(partial, output)
    except BaseException:
        print(
            f"build did not complete; partial directory retained at {partial}",
            file=sys.stderr,
        )
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    create = subparsers.add_parser(
        "create-order", help="derive one explicit MLP order JSON file"
    )
    create.add_argument("--input", type=Path, required=True)
    create.add_argument("--strategy", choices=STRATEGIES, required=True)
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--seed", default="int-llm-layout-random-v1")
    create.add_argument("--max-neurons", type=int, default=512)

    build = subparsers.add_parser(
        "build-set", help="create original/smooth/spread/random MGW variants"
    )
    build.add_argument("--input", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--seed", default="int-llm-layout-random-v1")
    build.add_argument("--max-neurons", type=int, default=512)
    build.add_argument(
        "--microgpt-oracle",
        action="store_true",
        help="require identical complete MicroGPT logit hashes",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.max_neurons < 2:
        raise SpikeError("--max-neurons must be at least 2")
    if args.command == "create-order":
        document = build_order_document(
            args.input,
            args.strategy,
            seed=args.seed,
            max_neurons=args.max_neurons,
        )
        write_json_exclusive(args.output, document)
        print(f"created:  {args.output}")
        for score in document["metadata"]["layer_scores"]:
            print(
                f"layer {score['layer']}: {score['original_score']} -> "
                f"{score['selected_score']} "
                f"({score['selected_over_original']}x)"
            )
    elif args.command == "build-set":
        build_set(
            args.input,
            args.output_dir,
            seed=args.seed,
            max_neurons=args.max_neurons,
            microgpt_oracle=args.microgpt_oracle,
        )
        print(f"created: {args.output_dir}")
    else:
        raise AssertionError(args.command)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, SpikeError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
