# Verified complete-model results

This file reports hash-pinned TinyLlama-1.1B-Chat-v1.0 validation records. It
separates vocabulary-only permutation from the later all-axis composition and
separates exact checkpoint results from floating-point inference observations.
Timings are intentionally omitted because these runs were correctness gates,
not controlled performance benchmarks.

> [!NOTE]
> Source hashes below identify the exact files used for the retained runs.
> Comment-only copyright and SPDX headers were added afterwards, so those
> historical hashes intentionally do not match the current files. The
> old-to-current mapping is recorded in
> [`SOURCE_PROVENANCE.md`](SOURCE_PROVENANCE.md).

## What has and has not been proved

| Checkpoint path | Transformation | Structural result | Inverse result | Inference result |
| --- | --- | --- | --- | --- |
| Q16.48 MGW | vocabulary only | all 64,000 embedding/head rows; every other byte equal | full file passed `cmp` | 80/80 greedy reference tokens |
| BF16 SafeTensors | vocabulary only | all 64,000 embedding/head rows; every other byte equal | full file passed `cmp` | no direct FP inference claim; exported MGW exactly matched the MGW-first artifact |
| Q16.48 MGW | all axes | every prescribed matrix/vector axis of all 201 learned tensors; non-weight bytes equal | each component passed an exact inverse gate; no final composed inverse artifact was retained | 80/80 greedy reference tokens |
| BF16 SafeTensors | all axes | every prescribed matrix/vector axis of all 201 learned tensors; header bytes equal | full file passed `cmp` | 48/48 top-1 agreement in the retained FP control, with nonzero logit drift |

The model contains exactly 1,100,048,384 learned scalar parameters in 201
tensors. Its BF16 checkpoint stores 2,200,096,768 learned-weight bytes; its
Q16.48 MGW stores 8,800,387,072 learned-weight bytes.

## 1. Vocabulary-only Q16.48 result

This result applies the token map only where token IDs are actual tensor axes:

```text
model.embed_tokens.weight  [32,000, 2,048]
lm_head.weight             [32,000, 2,048]
```

Those two matrices occupy 1,048,576,000 bytes. The other 7,751,830,496 bytes,
including the complete 22-layer transformer, were required to remain
byte-identical.

### Frozen code and inputs

```text
original MGW bytes          8,800,406,496
original MGW SHA-256        7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
token_permutation.py        e4c9d22b4dbdd8c17bda6fd9b75c41e9e0b65710fddd82dfd439879ac092d061
compare_runs.py             27dd885e85aa175e16c19736a44844450aa17d4f0118531d703466623a6619bc
token_map.h                 e324e097382e002802eebb4760f0b85924b1e351b3fe470ac9eb99755a1f1318
source/llama_int.c          859cfcd0f4020680295442ef27f6f14cf5c7bd8febc7d49adce7acaa4096c682
```

### Artifact and structural results

```text
key fingerprint             c3da6da58d53ac032f2d30907564c439
TPMAP SHA-256               246a9873f2804d65ecf7e39653e0508b4eaec61ba8af671ee168f332aed48c72
moved token IDs             31,999/32,000
permuted MGW SHA-256        83c619833bc78115e1928095058165ab96c948bf5603597c48a7cc0d7c85dcc7
restored MGW SHA-256        7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
non-vocabulary SHA-256      d87c41251607fb2dd63b6fed4dd02ce257c7caab94ca0926cad3e6d4b50dd011
```

Every destination row in both matrices matched its prescribed original row.
The restored 8.8 GB file passed whole-file `cmp` against the original.

### Integer inference result

The original and permuted models used the same copied runtime and reference
tokens. The permuted model used the TPMAP only at tokenization, sampling, and
decoding boundaries.

```text
france_capital:  20/20
story_beginning: 20/20
simple_math:     20/20
meaning_of_life: 20/20
TOTAL:           80/80
```

Both canonical result streams hashed to:

```text
a887f7a8e27717d589dd9f3015c8a81fc9ab9544549ae5b5bd32cf693265985f
```

The complete retained record is
[`validation/2026-07-31-ubuntu-x86_64/`](validation/2026-07-31-ubuntu-x86_64/).

## 2. Vocabulary-only direct BF16 result

The implementation represented by the recorded `safetensors_permutation.py`
hash was rerun against the original single-file BF16 checkpoint. It copied raw
BF16 rows and performed no FP arithmetic or dtype conversion.

```text
checkpoint bytes             2,200,119,864
checkpoint SHA-256           6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933
safetensors_permutation.py   64ca34d90f58c5fe149f5e9728342c876d4adc163de80b3ab70b343584f3f94c
permuted SHA-256             1a9abc6bdeeb915637950bdeccf1e994de0af6e154908f90282aa7d99a6cb708
restored SHA-256             6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933
non-vocabulary SHA-256       dc9c7be7569127194eaad52ded4567dd2322d0fc49268fbb7392a6fcdbb82c0e
verification-log SHA-256     fa58dff88befa3d0fb3a9f45a014ccf91e0cd4dc93d7b84fb80e90b69b799d12
```

Both `[32000, 2048]` BF16 matrices are 131,072,000 bytes. All 64,000
prescribed rows passed, the other 1,937,975,864 file bytes matched, and the
inverse artifact passed whole-file `cmp`.

The earlier frozen FP run used an older script revision and produced the same
permuted, restored, and complementary-stream hashes. The later rerun is
recorded alongside it in
[`validation/2026-08-01-ubuntu-x86_64-fp/`](validation/2026-08-01-ubuntu-x86_64-fp/).

### Cross-format result

For this checkpoint and the pinned `int-llm` exporter, the two complete routes
were byte-identical:

```text
BF16 --export Q16.48--> MGW --permute--> permuted MGW
BF16 --permute--> permuted BF16 --export Q16.48--> permuted MGW
```

The original exports matched at SHA-256 `7e8218d7...e32a8`; both permuted
exports matched at `83c61983...dcc7`. Direct FP-to-FP movement is therefore
sufficient for the permutation. Passing through Q16.48 adds no permutation
benefit; any difference for a different source model would be a quantization
effect, not a requirement of the map.

This record did not run a floating-point framework comparison. Its inference
evidence is the byte-identical exported MGW, which is the artifact used in the
80/80 integer gate.

## 3. All-axis Q16.48 result

The final MGW artifact composes four independent maps:

```text
original
  -> per-layer SwiGLU-neuron permutations
  -> per-layer GQA-aware whole-head permutations
  -> vocabulary permutation
  -> one global residual hidden-basis permutation
```

The direct verifier reconstructed the row and column source map for every
matrix from the original model and keys. It did not merely compare adjacent
sequential stages.

### Coverage and artifacts

```text
complete MGW bytes           8,800,406,496
transformed tensors          201/201
learned-weight bytes         8,800,387,072
non-weight format bytes      19,424
learned-weight file coverage 99.999779%
non-fixed-axis scope         8,800,296,960 bytes (99.998755%)
original SHA-256             7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
all-axis SHA-256             cdf130d976a295fb5377a4dd3912fc83ed9f4b8fb160f335a189f7d53156df4b
non-weight SHA-256           09c2289fad6133dee26acd63292ca215ffc7e729fe56fafb18591ffb528207f2
direct verifier SHA-256      ace6cd0affa8cb83284b8263ba8b2f3c2e7270575a08640683a96d6459302c52
verification-log SHA-256     89d7eb92d068c39c6ad2cc6295af1d4d5289c208b2f32f7bbe4dbc81df1d6220
```

“Non-fixed-axis scope” counts learned scalar bytes whose destination row,
column, or vector coordinate is not an identity fixed point. It is not a claim
that every one of those bytes has a distinct numeric value from its source.

### Integer inference result

The unchanged Q16.48 runtime needed only the vocabulary TPMAP at its external
boundary; the MLP, head, and residual maps were baked into the weights.

```text
TOTAL                        80/80
canonical output SHA-256     a887f7a8e27717d589dd9f3015c8a81fc9ab9544549ae5b5bd32cf693265985f
complete inference-log SHA-256
                             0a94670727c29832585bbe313f1f2480a80dd6577626858230fa880872a03db0
```

### Inverse boundary

MLP, attention-head, vocabulary, and residual-basis converters each passed
byte-exact complete-file inverse tests in their component gates. The final
8.8 GB four-map artifact was directly verified against the original, but a
second full artifact produced by reversing the entire composed chain was not
retained. This result therefore does **not** claim a final composed `cmp` gate.

See
[`validation/2026-08-01-ubuntu-x86_64-all-axis-mgw/`](validation/2026-08-01-ubuntu-x86_64-all-axis-mgw/)
and the component READMEs under [`experiments/`](experiments/).

## 4. All-axis direct BF16 result

The SafeTensors implementation applies the same four map families in one pass.
BF16 scalars are moved as two opaque bytes; no value is decoded, converted,
rounded, or quantized.

### Checkpoint result

```text
complete file bytes          2,200,119,864
transformed tensors          201/201, all BF16
learned-weight bytes         2,200,096,768
header/non-weight bytes      23,096
learned-weight file coverage 99.998950%
non-fixed-axis scope         2,200,074,240 bytes (99.997926%)
original SHA-256             6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933
all-axis SHA-256             c41205309b17ff45eb7d0cdfdd769822a564c10a577ddf05467fe3133cf7ea15
restored SHA-256             6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933
unchanged-header SHA-256     b0a94c8dbcc45c92c92cef6650abfdfe15324cea22524d3ab0bc7b59e712f9b4
converter SHA-256            4feb6c87595a3ecbf29f6e524a132fedf9c46d66f2352c05c401fc61eb6995ed
verification-log SHA-256     baea500fae77de8fb08e64e742511cb8512549ab8b4056df773eeb10cce06093
```

Every matrix axis and norm-vector entry matched its prescribed original
coordinate. The inverse artifact passed whole-file `cmp`.

### Floating-point inference control

PyTorch 2.13.0 CPU and Transformers 5.14.1 evaluated three sequences of 16
positions with eager attention. Inputs were mapped to physical token IDs and
the 32,000 output logits were restored to logical order before comparison.

```text
compared logits              1,536,000
exact FP32-reported values   287,377
maximum absolute difference 0.5
mean absolute difference    0.03125637397
RMS difference              0.04449000289
top-1 agreement             48/48
minimum top-5 overlap       4/5
mean top-5 overlap          4.8541667/5
comparison JSON SHA-256     b2056f535e00d1795a527bbfdf0ea29f1f24dc2902ea8f6f3e0fef60329f09b4
```

This is the expected distinction between checkpoint reversibility and FP
execution: changed column order changes finite-precision reduction order. The
sample confirms a complete forward pass and the reported decisions; it does
not guarantee exact logits, top-1 agreement, or identical generated text for
arbitrary future inputs.

See
[`validation/2026-08-01-ubuntu-x86_64-all-axis-fp/`](validation/2026-08-01-ubuntu-x86_64-all-axis-fp/).

## Claim boundary

These records support reversible coordinate transformation, exact structural
verification, exact integer regression behavior on the tested prompts, and a
drift-reporting FP control. They do not support claims of encryption, model
confidentiality, novel symmetry theory, general model quality, pruning, or
runtime acceleration.
