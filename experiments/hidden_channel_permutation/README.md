# Residual hidden-basis permutation

Status: validated component of the all-axis transformation. It applies one
global permutation to residual-stream coordinates and compensates every
learned tensor that consumes or produces that stream. It is an equivalent
model representation, not encryption or model confidentiality.

## Transformation

Let `S` be a permutation matrix and represent every residual vector as
`h' = S h`. The stored weights move as follows:

```text
embeddings and learned norm vectors:  S axis
Q/K/V, gate/up, and output-head input columns:  compensate S^-1
O and down-projection output rows:  produce the S basis
```

Concretely, the converter permutes:

- hidden columns of token/position embeddings and the output head;
- hidden input columns of Q, K, V, gate, and up projections;
- hidden output rows of attention O and MLP down projections; and
- entries of every learned RMSNorm vector.

Residual additions remain valid because every residual branch uses the same
global basis. Q/K/V *output* coordinates are deliberately left canonical, so
the runtime's attention-head layout and RoPE pairs/frequencies do not change.
An independent permutation inside Q/K heads would be a different,
RoPE-constrained transformation.

All stored values remain Q16.48 `int64_t` bytes. The converter performs only
row, column, and vector movement; it does no arithmetic on the weights.

## Smallest whole-model move: swap two hidden coordinates

Two arbitrary scalar weights cannot generally be exchanged without changing
the function. A legal two-coordinate move is instead one global residual-basis
transposition. For the committed 32-coordinate MicroGPT model, swapping hidden
coordinates 0 and 31 propagates through all 9 learned matrices:

| Stored tensor axis | Matrices | Physically different scalar positions |
| --- | --- | ---: |
| hidden columns | `wte`, `wpe`, `lm_head`, Q, K, V, `mlp_fc1` | 572 |
| hidden rows | attention O, `mlp_fc2` | 320 |
| **total** | **9/9 learned matrices** | **892/14,272** |

The remaining scalar positions are unchanged because one transposition moves
only two of 32 coordinate lanes. `tokenizer.uchars`, `rng.state`, headers, and
tensor metadata remain byte-identical. This is a minimal visual example of the
same global symmetry used by the full hidden-basis experiment.

## Staged gates

### 1. Committed MicroGPT checkpoint

The 115,576-byte `source/model.mgw` has a 32-coordinate residual stream. The
spike classified and transformed all 9 learned matrices, covering all 114,176
weight bytes. Its exact-output harness evaluated all 27 starting tokens at all
8 positions and hashed all 5,832 logits. Original and transformed models
matched exactly:

```text
logits FNV-1a-64       1a0d733eab674a86
20 samples FNV-1a-64   f3b731da0b03b1f9
```

The inverse passed whole-file `cmp`.

### 2. Llama-style fixture

A two-layer fixture covers token embeddings, all learned norms, GQA attention
with a deterministic rotary analogue, SwiGLU, residual additions, and the
final output head. It passed exact integer forward comparisons, prescribed-axis
verification, byte-exact inverse conversion, a tied-output-head edge case, a
metadata-tamper rejection, and the dependency-free fallback path.

### 3. Full TinyLlama Q16.48 checkpoint

The full experiment used one 2,048-coordinate map across the entire 22-layer
TinyLlama checkpoint:

```text
learned tensors               201/201
learned-weight bytes          8,800,387,072
non-weight format bytes       19,424
moved hidden coordinates      2,046/2,048
tool SHA-256                  0d858ba1ac6e8589e578d2b9dda5d8323d8ee08e9a323e6136d8a614351fc6f2
key SHA-256                   8a7dcdcf038eb15f6188314087a48ca92bec7ae8af824974e314fc00bc2926ef
original SHA-256              7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
permuted SHA-256              c0c70d49289f8aa8e8571b29a1a6ee47abe2a318ad962ab23369b682aa3a0bab
restored SHA-256              7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
unchanged/non-weight SHA-256  09c2289fad6133dee26acd63292ca215ffc7e729fe56fafb18591ffb528207f2
```

The structural verifier accepted all 201 learned tensors, and the inverse
artifact passed whole-file `cmp`. The unchanged runtime used real GQA, RoPE,
KV caching, RMSNorm, SwiGLU, and residual additions with no sidecar map:

```text
TOTAL                         80/80
canonical output SHA-256      a887f7a8e27717d589dd9f3015c8a81fc9ab9544549ae5b5bd32cf693265985f
complete inference-log SHA-256 40a6b969d58eed7b192b7525c6cffb98268a1169914b9b23f4309c91336eb1fe
```

Single observed wall times were 24.24 seconds for conversion, 8.61 seconds for
structural verification, 51.68 seconds for inference, and 25.08 seconds for
inverse conversion. These are retained execution records, not performance
claims.

## Commands

```sh
python3 experiments/hidden_channel_permutation/hidden_permutation.py \
  inspect source/model.mgw

python3 experiments/hidden_channel_permutation/hidden_permutation.py \
  convert \
  --input source/model.mgw \
  --output toy.hidden-permuted.mgw \
  --key-file experiments/hidden_channel_permutation/toy-test-key.txt

python3 experiments/hidden_channel_permutation/hidden_permutation.py \
  verify \
  --input source/model.mgw \
  --output toy.hidden-permuted.mgw \
  --key-file experiments/hidden_channel_permutation/toy-test-key.txt
```

For a prescribed coordinate transposition, generate a source-bound explicit
order and use it in place of `--key-file`:

```sh
python3 experiments/hidden_channel_permutation/make_hidden_swap.py \
  --input source/model.mgw \
  --output hidden-swap-0-31.json \
  --left 0 --right 31

python3 experiments/hidden_channel_permutation/hidden_permutation.py \
  convert \
  --input source/model.mgw \
  --output toy.hidden-swap-0-31.mgw \
  --permutation-file hidden-swap-0-31.json

python3 experiments/hidden_channel_permutation/hidden_permutation.py \
  verify \
  --input source/model.mgw \
  --output toy.hidden-swap-0-31.mgw \
  --permutation-file hidden-swap-0-31.json
```

The JSON format is `int-llm-hidden-order-v1`.
`new_to_old[new_physical_coordinate] = old_coordinate`; the array must contain
every hidden-coordinate ID exactly once and is bound to the source checkpoint
SHA-256. The inverse conversion uses the same file with `--inverse`.

To compose `N` deterministic random transpositions, use `--random-swaps`
(or its shorter alias `--swaps`) and a recorded seed:

```sh
python3 experiments/hidden_channel_permutation/make_hidden_swap.py \
  --input source/model.mgw \
  --output hidden-random-10000.json \
  --random-swaps 10000 \
  --seed hidden-layout-experiment-1
```

The generator starts from the identity order, swaps two distinct physical
coordinate positions per iteration, and writes the final composed order. The
checkpoint converter still runs once; it does not rewrite the model 10,000
times. Repeated transpositions can cancel, so the reported number of coordinates
that finally move can be smaller than twice the iteration count. The seed is
stored in metadata for reproducibility and is not a secret or security key.

For hidden width `H`, there are `H * (H - 1) / 2` possible single
transpositions and `H!` possible final coordinate orders. Every final order can
be expressed as transpositions; an intentionally chosen permutation needs at
most `H - 1`, while a random-transposition sequence may be longer and may revisit
the same final order. If the sequence length is fixed at exactly `N`, its final
permutation parity is fixed by `N`, so many different swap sequences necessarily
collapse to the same final layout.

The retained
[`2026-08-02` TinyLlama record](../../validation/2026-08-02-ubuntu-x86_64-hidden-random/)
composes 10,000 random transpositions into one 2,048-coordinate order, verifies
all 201 learned tensors, restores the full checkpoint byte-for-byte, and passes
the 80/80-token inference gate.

Run the committed MicroGPT, Llama/GQA, tied-head, inverse, tamper, and fallback
gates with:

```sh
python3 -m unittest -v test_hidden_channel_permutation
```

## Interpretation

Global residual-coordinate permutation is a known transformer gauge symmetry;
the algebra itself is not claimed as novel. The useful result here is a strict
MGW tensor classifier and bit-exact integer validation across every learned
TinyLlama tensor. The strongest composition with the independent token, MLP,
and attention-head maps is documented in
[`../combined_coordinate_permutation/`](../combined_coordinate_permutation/).
