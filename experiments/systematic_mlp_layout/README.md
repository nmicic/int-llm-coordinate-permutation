# Systematic MLP layout

Status: small-model exploratory spike. The transformation uses the established
MLP-neuron symmetry; this experiment studies explicit physical orders rather
than proposing a new symmetry.

## Question

Can the paired MLP-neuron axis be arranged systematically instead of being
left in checkpoint order or permuted randomly?

For each neuron, the tool concatenates every matching input-projection row and
output-projection column. For the committed MicroGPT model this is:

```text
profile(i) = mlp_fc1[i, :] + mlp_fc2[:, i]
```

It then scores an order by summing exact L1 distances between adjacent profiles.
The arithmetic uses the stored signed Q16.48 integers directly.

The available strategies are:

- `original`: identity order;
- `smooth`: greedily construct paths from every start, then apply deterministic
  2-opt while minimizing adjacent distance;
- `spread`: use the corresponding maximizing heuristic; and
- `random`: use a reproducible seeded Fisher-Yates permutation.

`smooth` and `spread` are heuristic seriation/Hamiltonian-path solutions. They
do not claim global optimality.

## Recorded MicroGPT result

Using seed `int-llm-layout-spike-2026-08-02`:

| Layout | Exact adjacency score | Relative to original | Moved |
| --- | ---: | ---: | ---: |
| original | 326549568661222969 | 1.000000000000× | 0/128 |
| smooth | 253346772469892160 | 0.775829450667× | 127/128 |
| spread | 379320021242649857 | 1.161600129493× | 128/128 |
| random | 329322365204678992 | 1.008491196466× | 126/128 |

All four files passed prescribed row/column verification. The complete
MicroGPT oracle evaluated all 27 starting tokens at all eight positions and
matched all 5,832 logits exactly:

```text
forwards=216 logits=5832
logits_fnv64=1a0d733eab674a86
samples_fnv64=f3b731da0b03b1f9
```

The models are derived artifacts and are not committed. Recreate them with:

```sh
python3 experiments/systematic_mlp_layout/mlp_layout.py build-set \
  --input source/model.mgw \
  --output-dir /tmp/int-llm-layouts \
  --seed int-llm-layout-spike-2026-08-02 \
  --microgpt-oracle
```

Each variant directory contains `model.mgw` and its source-bound
`mlp-order.json`. `summary.json` records source and output hashes, exact scores,
map paths, and the oracle output. Existing output directories are never
overwritten.

Create only one order artifact with:

```sh
python3 experiments/systematic_mlp_layout/mlp_layout.py create-order \
  --input source/model.mgw \
  --strategy smooth \
  --output smooth-order.json
```

The order can then be applied, verified, and inverted by the normal MLP tool's
`--permutation-file` path.

## Scale boundary

Exact pairwise profile distances require O(n²) memory and O(n²d) work for `n`
neurons of profile width `d`. The tool therefore refuses `smooth` and `spread`
above 512 neurons unless `--max-neurons` is raised deliberately. This first
geometry experiment is intended for the complete 128-neuron fixture, not for a
5,632-neuron TinyLlama layer.

A large-model layout should normally start from compact profiler-derived
features or an externally supplied explicit order rather than an all-pairs raw
weight-distance matrix.

## Claim boundary

No weight value, weight multiset, matrix shape, parameter count, or dense GEMM
operation count changes. “Smooth” and “spread” refer only to local adjacency in
the chosen physical neuron order. They do not mean dense versus sparse and are
not performance results.

Profile-guided hot/cold grouping is a separate next experiment. It needs a
declared corpus and metric, a block-concentration measurement, and a runtime or
storage consumer before any operational benefit can be claimed.
