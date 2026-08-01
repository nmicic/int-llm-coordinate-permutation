# All-axis FP-to-FP SafeTensors tool

Status: validated direct implementation. The converter applies the same token,
MLP-neuron, GQA attention-head, and global residual-basis maps as the MGW
experiment directly to a single-file Llama SafeTensors checkpoint.

## What “FP-to-FP” means

BF16, F16, and F32 scalar elements are treated as opaque byte strings. The
converter moves complete stored elements; it never decodes floating-point
values, converts dtype, quantizes, or performs arithmetic. Consequently:

- checkpoint conversion and inverse conversion can be byte-exact;
- the transformation does not require FP → INT → FP conversion; but
- FP inference need not be bit-identical because compensated column
  permutations reorder floating-point reductions.

The tool is currently strict and intentionally narrow: one unsharded
SafeTensors file, `model_type="llama"`, standard Hugging Face tensor names, and
an external `config.json`. It rejects any unclassified tensor rather than
silently weakening the all-learned-weight claim.

## Full TinyLlama BF16 gate

The full validation reused the exact TPMAP and three internal keys from the MGW
all-axis run:

```text
checkpoint bytes               2,200,119,864
learned tensors                201/201, all BF16
learned-weight bytes           2,200,096,768
SafeTensors header bytes       23,096
learned-weight/file ratio      99.998950%
non-fixed-axis scope           2,200,074,240 bytes (99.997926%)
original SHA-256               6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933
all-axis SHA-256               c41205309b17ff45eb7d0cdfdd769822a564c10a577ddf05467fe3133cf7ea15
restored SHA-256               6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933
unchanged-header SHA-256       b0a94c8dbcc45c92c92cef6650abfdfe15324cea22524d3ab0bc7b59e712f9b4
converter SHA-256              4feb6c87595a3ecbf29f6e524a132fedf9c46d66f2352c05c401fc61eb6995ed
verification-log SHA-256       baea500fae77de8fb08e64e742511cb8512549ab8b4056df773eeb10cce06093
```

Direct verification checked both prescribed axes of every matrix and every
norm-vector entry against the original. The inverse artifact passed whole-file
`cmp`. Single observed wall times were 7.16 seconds for conversion, 4.90
seconds for verification, and 7.09 seconds for inverse conversion; these are
execution records, not performance claims.

## Floating-point inference control

PyTorch 2.13.0 CPU and Transformers 5.14.1 evaluated three 16-token sequences.
Inputs were mapped into the physical token namespace and the 32,000 output
columns were mapped back before comparison:

```text
compared logits                1,536,000
exact FP32-reported values     287,377
maximum absolute difference   0.5
mean absolute difference      0.0312564
RMS difference                0.0444900
top-1 agreement               48/48
minimum top-5 overlap         4/5
mean top-5 overlap            4.8542/5
comparison JSON SHA-256       b2056f535e00d1795a527bbfdf0ea29f1f24dc2902ea8f6f3e0fef60329f09b4
```

This is exactly the expected FP result: the stored model transformation is
lossless and mathematically compensated, while finite-precision reduction
order changes perturb logits. The small sample establishes a successful full
forward control, not a general guarantee that every future decoding decision
will remain unchanged.

## Commands

```sh
python3 experiments/safetensors_coordinate_permutation/all_axis_safetensors.py \
  inspect model.safetensors --config config.json

python3 experiments/safetensors_coordinate_permutation/all_axis_safetensors.py \
  convert \
  --input model.safetensors \
  --output model.all-axis.safetensors \
  --config config.json \
  --map token.tpmap \
  --mlp-key-file mlp-key.bin \
  --attention-key-file attention-key.bin \
  --hidden-key-file hidden-key.bin

python3 experiments/safetensors_coordinate_permutation/all_axis_safetensors.py \
  verify \
  --input model.safetensors \
  --output model.all-axis.safetensors \
  --config config.json \
  --map token.tpmap \
  --mlp-key-file mlp-key.bin \
  --attention-key-file attention-key.bin \
  --hidden-key-file hidden-key.bin
```

The committed tests cover mixed BF16/F16/F32 tensors, NumPy and dependency-free
paths, exact inverse, metadata tampering, tied embeddings, and a complete
two-layer FP Llama/GQA/RoPE/SwiGLU forward comparison:

```sh
python3 -m unittest -v test_safetensors_coordinate_permutation
```

The complete sanitized record is in
[`../../validation/2026-08-01-ubuntu-x86_64-all-axis-fp/`](../../validation/2026-08-01-ubuntu-x86_64-all-axis-fp/).
