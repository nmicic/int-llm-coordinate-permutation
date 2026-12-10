# int-llm coordinate permutation

**Reordering TinyLlama-1.1B’s vocabulary, neurons, attention heads and residual coordinates moved all 201 learned tensors.** Reversing the BF16 SafeTensors transformation restored the original checkpoint byte for byte. The Q16.48 version matched all 80 tested greedy tokens against the original integer model. [Transformation results](RESULTS.md)

In a PyTorch CPU comparison of the BF16 checkpoints, the top choice stayed the same at all 48 positions. Of the 1,536,000 reported logits, 1,248,623 (81.3%) changed, with a maximum absolute difference of 0.5. Reordering the coordinates changes the order of floating-point additions. [Floating-point validation record](validation/2026-08-01-ubuntu-x86_64-all-axis-fp/README.md)

The tools support Q16.48 MGW and BF16/F16/F32 SafeTensors. Run `make test` with Python 3.10+ and a C compiler for the small checkpoint fixtures. [Original C reference](https://github.com/nmicic/int-llm) · [Project article](https://huggingface.co/blog/nmicic/int-llm-coordinate-permutation)

**Nenad Micic, Belgium** · [LinkedIn](https://be.linkedin.com/in/nenadmicic) · [ORCID](https://orcid.org/0009-0005-6816-8621) · [Citation and BibTeX](citation.md) · [All versions on Zenodo](https://doi.org/10.5281/zenodo.25017385)

Two scopes are implemented and deliberately kept distinct:

| Scope | What moves | Implementation |
| --- | --- | --- |
| Vocabulary only | all rows of the input embedding and any separately stored output head | `safetensors_permutation.py` and `token_permutation.py` |
| All axes | vocabulary rows, SwiGLU neurons, GQA-aware whole heads, and the global residual hidden basis | `experiments/safetensors_coordinate_permutation/` and the MGW component tools under `experiments/` |

> [!IMPORTANT]
> These are known exact-arithmetic parameter symmetries and reversible token
> namespaces—not encryption, private weights, or a new cryptographic primitive.
> A public base checkpoint makes the transformations especially easy to
> analyze or recover. See [`SECURITY.md`](SECURITY.md).

## Is coordinate permutation the same as quantization?

No. They change different parts of the checkpoint representation.

| Operation | Logical coordinate order | Stored scalar values | Relation to the original model |
| --- | --- | --- | --- |
| Coordinate permutation | reordered | copied bit-for-bit without modification | same mathematical function; FP execution may show reduction-order drift |
| Quantization | normally unchanged | replaced by lower-precision approximations | generally an approximate function relative to the original |

> Coordinate permutation changes where a stored value lives; quantization
> changes the value stored at a coordinate.

The two operations can be combined, but they are separate transformations and
should be validated separately. Some production quantizers also pack or reorder
weights for execution; that is an additional layout operation, not quantization
itself.

## Start with standard SafeTensors weights

Requirements are Python 3.10+ on a POSIX host. NumPy is optional for small
fixtures and strongly recommended for full checkpoints.

Create a token map from a private random key:

```sh
(umask 077; set -C; head -c 32 /dev/urandom > token.key)
python3 token_permutation.py create-map \
  --vocab 32000 --key-file token.key --output token.tpmap
```

The TPMAP contains the complete token permutation and inverse. It is sufficient
to translate token IDs at runtime; it is not a hash or an encryption key file.

For a specific vocabulary-row arrangement, use an explicit order instead of a
key. Position `j` in `new_to_old` names the original logical token row that will
be stored at physical row `j`:

```json
{
  "format": "int-llm-token-order-v1",
  "new_to_old": [2, 0, 3, 1]
}
```

For this four-token example:

```sh
python3 explicit_token_map.py \
  --vocab 4 \
  --permutation-file token-order.json \
  --output token.tpmap
```

The explicit order must contain every ID exactly once. The tool validates the
bijection, computes the inverse, and writes the same TPMAP1 format used by all
existing converters and runtimes.

### Option A: vocabulary-only permutation

This is the small, general operation: move every stored row of
`model.embed_tokens.weight` and, when present as a separate tensor,
`lm_head.weight`, without decoding any FP value.

```sh
python3 safetensors_permutation.py inspect model.safetensors

python3 safetensors_permutation.py convert \
  --input model.safetensors \
  --output model.token-permuted.safetensors \
  --map token.tpmap

python3 safetensors_permutation.py verify \
  --input model.safetensors \
  --output model.token-permuted.safetensors \
  --map token.tpmap
```

Restore the original row order and prove the file round trip:

```sh
python3 safetensors_permutation.py convert --inverse \
  --input model.token-permuted.safetensors \
  --output model.restored.safetensors \
  --map token.tpmap

cmp model.safetensors model.restored.safetensors
```

### Option B: all-axis permutation

The all-axis tool additionally derives independent per-layer MLP-neuron and
GQA-head maps plus one global residual-basis map. It classifies every learned
tensor and fails closed if the checkpoint does not match its supported Llama
layout.

```sh
(umask 077; set -C; head -c 32 /dev/urandom > mlp.key)
(umask 077; set -C; head -c 32 /dev/urandom > attention.key)
(umask 077; set -C; head -c 32 /dev/urandom > hidden.key)

python3 experiments/safetensors_coordinate_permutation/all_axis_safetensors.py \
  inspect model.safetensors --config config.json

python3 experiments/safetensors_coordinate_permutation/all_axis_safetensors.py \
  convert \
  --input model.safetensors \
  --output model.all-axis.safetensors \
  --config config.json \
  --map token.tpmap \
  --mlp-key-file mlp.key \
  --attention-key-file attention.key \
  --hidden-key-file hidden.key

python3 experiments/safetensors_coordinate_permutation/all_axis_safetensors.py \
  verify \
  --input model.safetensors \
  --output model.all-axis.safetensors \
  --config config.json \
  --map token.tpmap \
  --mlp-key-file mlp.key \
  --attention-key-file attention.key \
  --hidden-key-file hidden.key
```

For an inverse, add `--inverse`, use the all-axis artifact as `--input`, choose
a new restored-file path as `--output`, and supply the same four map inputs.

Both FP tools currently accept one unsharded SafeTensors file. The all-axis
tool is intentionally strict: it supports Llama architecture, standard Hugging
Face tensor names, an external `config.json`, and BF16/F16/F32 learned tensors.

## The required token boundary mapping

Let `P` be a bijection from original/logical IDs to permuted/physical IDs:

```text
physical_id = P(logical_id)
logical_id  = P^-1(physical_id)
```

The vocabulary rows move as follows:

```text
new_embedding[P(i)] = old_embedding[i]
new_lm_head[P(i)]   = old_lm_head[i]
```

Inputs must be mapped through `P`; output logits or sampled IDs must be mapped
back to logical order. Reordering weights without this boundary translation is
not an equivalent end-to-end model interface. The copied INT runtime implements
that boundary with `--token-map`; the FP comparison harness demonstrates it for
Hugging Face inference.

The three internal maps need no runtime sidecar. Their compensating row and
column moves are fully baked into the model weights.

## What the all-axis transformation does

Each map acts on a different model coordinate system:

| Tensor family | Row axis | Column axis |
| --- | --- | --- |
| token embedding / output head | vocabulary | residual hidden |
| Q projection | Q head | residual hidden |
| K/V projections | KV head | residual hidden |
| attention O projection | residual hidden | Q head |
| MLP gate/up projections | intermediate neuron | residual hidden |
| MLP down projection | residual hidden | intermediate neuron |
| learned RMSNorm vectors | residual hidden entries | — |

The attention map moves whole heads and preserves TinyLlama's GQA grouping.
Coordinates inside Q/K heads remain unchanged, so RoPE pairs and frequencies
remain canonical. The residual permutation is global because residual
additions require every branch to use the same basis.

TinyLlama's tested checkpoint contains:

| Property | Value |
| --- | ---: |
| Learned scalar parameters | 1,100,048,384 |
| Learned tensors | 201 |
| Vocabulary | 32,000 |
| Hidden size | 2,048 |
| Intermediate size | 5,632 |
| Q / KV heads | 32 / 4 |
| Transformer layers | 22 |
| BF16 SafeTensors file | 2,200,119,864 bytes |
| Q16.48 MGW file | 8,800,406,496 bytes |

“All learned tensors are transformed” does not mean every scalar byte must
differ. A random permutation can have fixed coordinates, and distinct
coordinates can contain equal values. The verifiers compare every destination
coordinate with its prescribed source coordinate and separately require format
metadata to remain byte-identical. Structural verification therefore covers
the complete checkpoint, including bytes that are not transformation targets.

## Explicit and possible layout uses

A permutation can make a chosen equivalent coordinate order part of the stored
checkpoint. Explicit order files currently cover vocabulary rows, MGW
MLP-neuron axes, and the global MGW residual hidden basis. The SafeTensors
all-axis path and the attention component tool still derive their internal maps
from keys.

The smallest global hidden-basis example swaps coordinates 0 and 31. This is
not a swap of two isolated scalar weights: it moves the same two coordinate
lanes through every learned matrix that consumes or produces the residual
stream. On the committed MicroGPT checkpoint, all 9 learned matrices change,
the direct verifier accepts every prescribed row and column, the inverse is
byte-exact, and all 5,832 checked Q16.48 logits remain identical. See
[`hidden_channel_permutation`](experiments/hidden_channel_permutation/) for the
explicit-order format and commands.

The same generator can compose a requested number of deterministic random
coordinate transpositions into one source-bound order. The converter applies
that final permutation in a single checkpoint pass; intermediate rewrites are
unnecessary.

The small-model
[`systematic_mlp_layout`](experiments/systematic_mlp_layout/) spike uses the
explicit MGW MLP path to generate original, smooth, spread, and seeded-random
orders. It measures exact adjacent-neuron weight-profile distance and verifies
the complete Q16.48 function. It is a local-layout experiment, not a sparsity
or performance claim.

Possible follow-up experiments include:

- arranging vocabulary rows by measured token frequency for paging or storage
  locality experiments;
- grouping frequently and infrequently activated MLP neurons within each layer
  for a sparse or offloaded runtime; and
- grouping channels or GQA-compatible whole heads for a downstream layout or
  quantization experiment.

These transformations are inputs to such experiments, not optimizations by
themselves. Dense GEMM shapes and operation counts are unchanged. Any benefit
requires a runtime, storage scheme, or quantizer that uses the resulting
contiguous groups, followed by controlled measurement.

The allowed orders also have different scopes: MLP-neuron maps are independent
per layer; attention maps are per layer but constrained by GQA grouping; the
vocabulary map and residual hidden-basis map are each global.

## Why keep the integer path?

The symmetry is dtype-independent, but Q16.48 is a stronger exact oracle for
internal column permutations:

- the MGW converter moves stored `int64_t` values without dequantization,
  rounding, or requantization;
- all prescribed rows, columns, and vectors can be checked byte-for-byte;
- supported integer dot products remain exact when a column permutation
  changes accumulation order; and
- deterministic generation can be compared by complete token lists and a
  canonical output hash.

Floating-point checkpoints can also be transformed without changing stored
scalar values and restored byte-for-byte. During FP inference, however,
compensated column permutations may reorder additions, so mathematically
equivalent models need not produce bit-identical logits. The repository reports
that drift instead of hiding it behind an exact-output claim.

## Native Q16.48 MGW path

For vocabulary-only conversion:

```sh
python3 token_permutation.py convert-mgw \
  --input tinyllama.mgw \
  --output tinyllama.token-permuted.mgw \
  --map token.tpmap

python3 token_permutation.py verify-mgw \
  --input tinyllama.mgw \
  --output tinyllama.token-permuted.mgw \
  --map token.tpmap
```

Build and use the copied runtime integration:

```sh
make runtime

./source/llama_int tinyllama.token-permuted.mgw \
  --native \
  --token-map token.tpmap \
  --ref-dir /path/to/TinyLlama-reference-files \
  --benchmark --profile
```

The MGW all-axis implementation is currently a sequence of the MLP, attention,
vocabulary, and hidden-basis converters under [`experiments/`](experiments/),
followed by a direct verifier that reconstructs both prescribed axes from the
original checkpoint. See the
[`combined coordinate README`](experiments/combined_coordinate_permutation/README.md)
for the exact commands and evidence.

Converters refuse to overwrite an output. If interrupted, they retain a
`.partial` file for explicit inspection or removal.

## Verification summary

The retained TinyLlama records establish four different results:

| Path | Scope | Main result |
| --- | --- | --- |
| Q16.48 MGW | vocabulary only | 64,000 prescribed rows, byte-exact inverse, 80/80 tokens |
| BF16 SafeTensors | vocabulary only | 64,000 prescribed rows, byte-exact inverse, exact agreement with MGW-first conversion |
| Q16.48 MGW | all axes | 201/201 learned tensors directly verified, 80/80 tokens |
| BF16 SafeTensors | all axes | 201/201 learned tensors, byte-exact inverse, 48/48 top-1 FP control |

An additional Q16.48 TinyLlama gate composed 10,000 deterministic random
hidden-coordinate transpositions into one explicit order. It directly verified
all 201 learned tensors, passed a complete-file inverse `cmp`, and matched 80/80
reference tokens. See the
[`2026-08-02` record](validation/2026-08-02-ubuntu-x86_64-hidden-random/).

The final composed MGW artifact was verified directly against the original but
was not retained through a second full 8.8 GB composed inverse artifact. Each
component converter has its own exact inverse gate. This distinction is
recorded explicitly in [`RESULTS.md`](RESULTS.md).

Run all committed fixture, inverse, tamper, fallback, and C-loader tests with:

```sh
make test
```

## Repository map

- `safetensors_permutation.py` — direct vocabulary-only SafeTensors tool.
- `explicit_token_map.py` — create a TPMAP1 sidecar from a specified
  `new_to_old` vocabulary-row order.
- `token_permutation.py` — TPMAP generation, ID translation, and
  vocabulary-only MGW conversion/verification.
- `experiments/safetensors_coordinate_permutation/` — one-pass all-axis
  SafeTensors converter, verifier, and FP inference comparator.
- `experiments/mlp_neuron_permutation/` — SwiGLU-neuron MGW converter.
- `experiments/attention_head_permutation/` — GQA-aware whole-head MGW
  converter.
- `experiments/hidden_channel_permutation/` — global residual-basis MGW
  converter and explicit fixed or deterministic-random order generator.
- `experiments/combined_coordinate_permutation/` — direct composed-axis MGW
  verifiers.
- `token_map.h` and `source/` — TPMAP C loader and pinned `int-llm` runtime
  integration.
- `RESULTS.md` and `validation/` — exact complete-model claims and records.
- `FORMAT.md`, `SECURITY.md`, and `SOURCE_PROVENANCE.md` — format, threat
  boundary, and copied-source audit.

The main public project remains
[`nmicic/int-llm`](https://github.com/nmicic/int-llm). This repository uses a
pinned copy of commit `1b80e024c5fadea955e3892578a36dbc80a8a0b5`; no
experimental change here has been applied to the main repository.

## Prior art and claim boundary

Vocabulary relabeling and coordinated neuron/head permutations are established
model symmetries. Relevant examples include
[Git Re-Basin](https://github.com/samuela/git-re-basin), transformer re-basin
work in [TransFusion](https://github.com/aimagelab/TransFusion), and broader
[rotation symmetry](https://github.com/zhengzaiyi/RotationSymmetry).

[ObfusLM (ACL 2025)](https://aclanthology.org/2025.acl-long.58/) also begins
with vocabulary and embedding/head permutation, then adds clustering, synthetic
embeddings, noise, and attack evaluation for a privacy claim. None of those
additional mechanisms are implemented here. This repository contributes
auditable conversion tools and exact/drift-reporting validation records, not a
claim to have discovered these symmetries or reproduced ObfusLM's privacy
system. See [`experiments/PRIOR_ART.md`](experiments/PRIOR_ART.md).

## Limits and non-claims

- Full-model evidence is for TinyLlama-1.1B-Chat-v1.0; fixture tests cover
  additional small Llama/GQA layouts.
- The all-axis SafeTensors path is single-file and Llama-specific; it is not a
  general sharded-checkpoint framework.
- The 80-token INT gate and 48-position FP control are regression evidence,
  not general model-quality guarantees.
- FP top-1 equality is not guaranteed for arbitrary prompts or decoding paths.
- No training or fine-tuning pipeline is implemented.
- Explicit user-provided orders currently cover vocabulary rows, MGW
  MLP-neuron axes, and the global MGW residual hidden basis. The attention
  component and SafeTensors all-axis paths remain key-derived.
- Model weights and tokenizers are not distributed here and retain their
  upstream licenses.
- MGW, SafeTensors, TPMAP, and config inputs are trusted research inputs; the
  parsers have not been audited as hostile-file parsers.
- No speedup, compression, cryptographic security, or novelty of the
  underlying symmetries is claimed.

## Background

The C reference and precision ladder document the checkpoint and arithmetic used in the MGW comparisons. [Original model artifact](https://huggingface.co/nmicic/int-llm) · [Original int-llm article](https://huggingface.co/blog/nmicic/int-llm) · [Precision-ladder article](https://huggingface.co/blog/nmicic/int-llm-precision-ladder)

## Cited by

Jiacheng Guo (2026) names Nenad Micic and links this repository in reference 35 of *Function-Preserving Rescaling Forges Weight Signatures, Shifting GPT-6 Astra and GPT-6.1 Sol Toward Decoys on Maps, Not Full Weights*. [Public reference list](https://zenodo.org/records/24667094#additional-details) · [Doi](https://doi.org/10.5281/zenodo.24667094)

<a name="related-int-llm-repositories"></a>

## All/Related int-llm repositories

| Repository | Contribution |
| --- | --- |
| [int-llm](https://github.com/nmicic/int-llm) | Provides the Q16.48 C reference for end-to-end MicroGPT training and TinyLlama-1.1B inference. |
| [int-llm-exact-inference](https://github.com/nmicic/int-llm-exact-inference) | CPU and CUDA matched the integer reference’s next-token scores on all 11 tested checkpoints, including Qwen2.5-7B-Instruct. [Benchmarks against PyTorch BF16](https://github.com/nmicic/int-llm-exact-inference/blob/6447d77fa4614942f51670f527c9884ab964458d/docs/MODEL_SUPPORT.md) |
| [int-llm-finetune](https://github.com/nmicic/int-llm-finetune) | Compares fixed-point and floating-point fine-tuning on ten pretrained checkpoints. The Phi-3-mini run trained one feed-forward layer with 75.5 million weights in a 3.82B-parameter model. [Phi-3 measurements](https://github.com/nmicic/int-llm-finetune/blob/b3fd3bd31f48e1ba0ab5e4b195fa41cbf2f9ac85/results/large-model/summary.md) |
| [int-llm-verilog](https://github.com/nmicic/int-llm-verilog) | A physical ULX3S FPGA reproduced all 417 bytes of MicroGPT inference output. In RTL simulation, training matched the quantized C reference after 32 optimizer steps. [Board captures](https://github.com/nmicic/int-llm-verilog/blob/55cfc6f24e0b4fbafa9a50e58d9c864861294169/docs/hardware/ulx3s-12f/README.md) |
| [int-llm-precision-ladder](https://github.com/nmicic/int-llm-precision-ladder) | Converts TinyLlama to mixed F11/F12 two-byte weights and checks its greedy choices against the Q16.48 reference. |
| [int-llm-q16-16](https://github.com/nmicic/int-llm-q16-16) | Measures how narrowing parameters, gradients and Adam moments changes MicroGPT training memory and held-out loss. |
| [int-llm-coordinate-permutation](https://github.com/nmicic/int-llm-coordinate-permutation) | Tests reversible changes to token, neuron, attention-head and residual-coordinate order in Llama checkpoints. |
| [int-llm-sql](https://github.com/nmicic/int-llm-sql) | Runs integer MicroGPT inference inside SQLite and compares the generated output with the C reference. |
| [int-llm-postscript](https://github.com/nmicic/int-llm-postscript) | Trains and samples MicroGPT in PostScript, reproducing the integer C checkpoint and training output byte for byte. |
| [int-llm-brainfuck](https://github.com/nmicic/int-llm-brainfuck) | Generates Brainfuck programs for integer MicroGPT inference and training and records their results against C. |
| [int-llm-viz](https://github.com/nmicic/int-llm-viz) | Shows the weights in a browser and replays all 122 recorded MicroGPT inference steps using BigInt. |

## License

Repository-owned code is Apache-2.0 © 2026 Nenad Mićić. The pinned
`source/` snapshot retains its upstream notices and provenance. See
[`LICENSE`](LICENSE), [`source/LICENSE`](source/LICENSE), and
[`SOURCE_PROVENANCE.md`](SOURCE_PROVENANCE.md).
