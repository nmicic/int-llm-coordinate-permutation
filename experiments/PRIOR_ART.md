# Prior-art and claim boundary

The exact transformations in this repository are engineering and validation
work around known parameter-space symmetries. They are not presented as the
discovery of token, neuron, attention-head, or residual-basis permutation.

## Closest symmetry work

- [Git Re-Basin (ICLR 2023)](https://arxiv.org/abs/2209.04836) treats hidden-unit
  permutation as a function-preserving model transformation and develops
  algorithms for aligning equivalent parameterizations.
- [Update Your Transformer to the Latest Release (ICML
  2025)](https://proceedings.mlr.press/v267/rinaldi25a.html) adapts re-basin
  methods to transformers, including attention-head permutations. Its authors
  publish the [TransFusion implementation](https://github.com/aimagelab/TransFusion).
- [Beyond the Permutation Symmetry of Transformers (ICML
  2025)](https://proceedings.mlr.press/v267/zhang25dk.html) develops a broader
  continuous rotation symmetry for transformer self-attention and publishes a
  [reference implementation](https://github.com/zhengzaiyi/RotationSymmetry).
- [Signed-Permutation Coordinate Transport for RMSNorm Transformers
  (2026)](https://arxiv.org/abs/2606.31963) identifies signed permutations as a
  residual-stream gauge compatible with RMSNorm and applies the construction
  to TinyLlama. The permutation-only residual transformation here is a strict
  subset of that class.

Those projects primarily study alignment, merging, task transfer, or transport
of coordinate-indexed objects. This repository chooses deterministic equivalent
layouts and uses an integer-native checkpoint as a bit-exact structural and
inference oracle. That is a useful implementation angle, not a novel-symmetry
claim.

## ObfusLM is a different claim

[ObfusLM (ACL 2025)](https://aclanthology.org/2025.acl-long.58/) begins with a
permuted vocabulary and embedding/head rows, then adds clustering, synthetic
embedding vectors, noisy weights, and embedding-inversion attack evaluation
under a `(k, epsilon)`-anonymity framing.

This repository implements none of those additional privacy mechanisms or
attack evaluations. It must be described as exact equivalent representations
and reversible token namespaces, not as ObfusLM-equivalent privacy protection.

As checked on 2026-08-01, the ACL Anthology record and paper do not link an
official source repository. That narrow statement does not assert that no
author code, private implementation, or later repository exists.

## What this repository can factually contribute

- auditable tools for token, SwiGLU-neuron, GQA-aware whole-head, and global
  residual-coordinate permutations;
- direct prescribed-axis verification and inverse conversion;
- exhaustive exact-output fixture hashing;
- full 22-layer TinyLlama Q16.48 evidence;
- direct verification of all 201 learned tensors and 8,800,387,072
  learned-weight bytes in the composed MGW model;
- a one-pass dtype-preserving SafeTensors counterpart with a byte-exact full
  inverse; and
- a quantitative FP inference control that reports reduction-order drift.

This is best framed as a reproducibility/tooling and systems artifact. It does
not claim cryptographic security, model privacy, performance improvement, or
originality of the underlying symmetry.
