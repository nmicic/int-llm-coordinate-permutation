# TinyLlama all-axis BF16 validation — 2026-08-01

## Scope

This record covers direct FP-to-FP application of the vocabulary, SwiGLU
neuron, GQA-aware whole-head, and global residual hidden-basis maps to the
single-file TinyLlama-1.1B-Chat-v1.0 SafeTensors checkpoint.

Stored BF16 scalar elements were moved as opaque two-byte values. The converter
performed no FP arithmetic, dtype conversion, quantization, or INT round trip.
The host was Ubuntu 24.04 x86-64. Large checkpoints, key material, and private
access details are not committed.

## Frozen code and inputs

```text
checkpoint bytes             2,200,119,864
checkpoint SHA-256           6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933
all_axis_safetensors.py      4feb6c87595a3ecbf29f6e524a132fedf9c46d66f2352c05c401fc61eb6995ed
safetensors_permutation.py   64ca34d90f58c5fe149f5e9728342c876d4adc163de80b3ab70b343584f3f94c
token_permutation.py         e4c9d22b4dbdd8c17bda6fd9b75c41e9e0b65710fddd82dfd439879ac092d061
mlp_permutation.py           2aec55c6bb2f9b7ddfc8f4e90f3a4c38cfdf668f281b89541bd9c845e7817210
attention_permutation.py     1a154c5f6890c223303fa9f42fae6472071254722cafc900e7c32c46041afd40
hidden_permutation.py        0d858ba1ac6e8589e578d2b9dda5d8323d8ee08e9a323e6136d8a614351fc6f2
compare_fp_inference.py      ffb47e57bd6cdd5e5b8f5ccee3aab3abd977afa5dbd98669814fa395ebb441c4
```

The run reused the exact TPMAP and internal keys pinned by the all-axis MGW
record.

## Checkpoint result

```text
transformed learned tensors  201/201, all BF16
learned-weight bytes         2,200,096,768
header/non-weight bytes      23,096
learned-weight/file ratio    99.998950%
non-fixed-axis scope         2,200,074,240 bytes (99.997926%)
all-axis SHA-256             c41205309b17ff45eb7d0cdfdd769822a564c10a577ddf05467fe3133cf7ea15
restored SHA-256             6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933
unchanged-header SHA-256     b0a94c8dbcc45c92c92cef6650abfdfe15324cea22524d3ab0bc7b59e712f9b4
verification-log SHA-256     baea500fae77de8fb08e64e742511cb8512549ab8b4056df773eeb10cce06093
```

Every prescribed matrix axis and norm-vector entry passed. The inverse
artifact passed whole-file `cmp` against the original checkpoint.

## Floating-point inference control

PyTorch 2.13.0 CPU and Transformers 5.14.1 used eager attention to evaluate
three sequences of 16 positions. Inputs were mapped to the physical vocabulary
and output logits were restored to logical order.

```text
reported-logit shape         [3, 16, 32,000]
compared values              1,536,000
exact values                 287,377
maximum absolute difference 0.5
mean absolute difference    0.03125637397170067
RMS difference              0.04449000288746808
top-1 agreement             48/48
minimum top-5 overlap       4/5
mean top-5 overlap          4.854166666666667/5
comparison JSON SHA-256     b2056f535e00d1795a527bbfdf0ea29f1f24dc2902ea8f6f3e0fef60329f09b4
```

The checkpoint transformation and inverse are byte-exact. FP inference is not:
column permutations change finite-precision reduction order. This small
control does not guarantee identical logits or decoding decisions for other
inputs.
