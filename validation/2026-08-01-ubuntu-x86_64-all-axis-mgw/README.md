# TinyLlama all-axis Q16.48 validation — 2026-08-01

## Scope

This record covers the final composition of vocabulary, per-layer SwiGLU
neuron, GQA-aware whole-head, and global residual hidden-basis permutations on
TinyLlama-1.1B-Chat-v1.0 in native Q16.48 MGW format.

The host was Ubuntu 24.04 x86-64. Large model files, key material, TPMAP
sidecars, binaries, and private access details are not committed.

## Frozen code and inputs

```text
original MGW bytes           8,800,406,496
original MGW SHA-256         7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
token_permutation.py         e4c9d22b4dbdd8c17bda6fd9b75c41e9e0b65710fddd82dfd439879ac092d061
mlp_permutation.py           2aec55c6bb2f9b7ddfc8f4e90f3a4c38cfdf668f281b89541bd9c845e7817210
attention_permutation.py     1a154c5f6890c223303fa9f42fae6472071254722cafc900e7c32c46041afd40
hidden_permutation.py        0d858ba1ac6e8589e578d2b9dda5d8323d8ee08e9a323e6136d8a614351fc6f2
all_axis_verify.py           ace6cd0affa8cb83284b8263ba8b2f3c2e7270575a08640683a96d6459302c52
source/llama_int.c           859cfcd0f4020680295442ef27f6f14cf5c7bd8febc7d49adce7acaa4096c682
```

```text
TPMAP SHA-256                246a9873f2804d65ecf7e39653e0508b4eaec61ba8af671ee168f332aed48c72
MLP key SHA-256              ffcdba10390ff46e72aebb0264d73f2a52721c15e1d9b7ef212cae1a405f43d3
attention key SHA-256        61b77b9e093297ed3ac4ad8fcee099c5b5648c94b208664eeab92641f5d35ed2
hidden key SHA-256           8a7dcdcf038eb15f6188314087a48ca92bec7ae8af824974e314fc00bc2926ef
```

## Structural result

The artifact was built as four sequential conversion stages. The direct final
verifier independently reconstructed the prescribed row and column source
indices for every tensor from the original checkpoint and keys.

```text
transformed learned tensors  201/201
learned-weight bytes         8,800,387,072
non-weight format bytes      19,424
learned-weight/file ratio    99.999779%
non-fixed-axis scope         8,800,296,960 bytes (99.998755%)
all-axis MGW SHA-256         cdf130d976a295fb5377a4dd3912fc83ed9f4b8fb160f335a189f7d53156df4b
non-weight SHA-256           09c2289fad6133dee26acd63292ca215ffc7e729fe56fafb18591ffb528207f2
verification-log SHA-256     89d7eb92d068c39c6ad2cc6295af1d4d5289c208b2f32f7bbe4dbc81df1d6220
```

All 201 learned tensors passed their prescribed vector or matrix-axis checks.
MGW header, configuration, tensor-index, and alignment bytes remained equal.

## Integer inference result

The copied runtime used the TPMAP only for logical/physical token translation;
the three internal-coordinate transformations required no runtime map.

```text
TOTAL                        80/80
canonical output SHA-256     a887f7a8e27717d589dd9f3015c8a81fc9ab9544549ae5b5bd32cf693265985f
complete inference-log SHA-256
                             0a94670727c29832585bbe313f1f2480a80dd6577626858230fa880872a03db0
```

## Inverse qualification

Each component converter passed a complete-file inverse test independently.
The final composed artifact was checked directly against the original, but a
second 8.8 GB artifact produced by reversing all four stages was not retained.
This record therefore makes no final composed `cmp` claim.
