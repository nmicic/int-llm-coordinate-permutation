# TinyLlama direct BF16 vocabulary validation — 2026-08-01

## Scope

This record tests direct vocabulary-row permutation of the original
TinyLlama-1.1B-Chat-v1.0 single-file safetensors checkpoint. The tool copies raw
BF16 rows and does not decode or re-encode floating-point values.

Its role is to confirm that the integer-native experiment does not depend on
INT conversion for the permutation itself. It is not a training/fine-tuning
implementation.

The host was Ubuntu 24.04 x86-64. Hostname and access paths are omitted. Large
checkpoints, key material, and TPMAP sidecars are not retained in Git.

## Original frozen run

```text
checkpoint bytes            2,200,119,864
checkpoint SHA-256          6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933
TPMAP SHA-256               246a9873f2804d65ecf7e39653e0508b4eaec61ba8af671ee168f332aed48c72
key fingerprint             c3da6da58d53ac032f2d30907564c439
safetensors_permutation.py  7453c414ff3bd546960b26dd6635efe0fdf3075f8e602ec08a2cb815b0ee1ac3
```

The checkpoint contains 201 BF16 tensors. Its two vocabulary-facing tensors
are each `[32000, 2048]` and 131,072,000 bytes.

## Direct permutation result

```text
permuted SHA-256            1a9abc6bdeeb915637950bdeccf1e994de0af6e154908f90282aa7d99a6cb708
restored SHA-256            6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933
non-vocabulary SHA-256      dc9c7be7569127194eaad52ded4567dd2322d0fc49268fbb7392a6fcdbb82c0e
```

All 32,000 rows of both vocabulary tensors passed. The other
1,937,975,864 bytes matched. The inverse artifact passed `cmp` against the
original file.

## Current-tool revalidation

The repository's current script was rerun on the same full checkpoint and
TPMAP after the all-axis implementation added read-only tensor properties to
the shared SafeTensors parser. The vocabulary-only output remained identical
to the original frozen run.

```text
safetensors_permutation.py  64ca34d90f58c5fe149f5e9728342c876d4adc163de80b3ab70b343584f3f94c
token_permutation.py        e4c9d22b4dbdd8c17bda6fd9b75c41e9e0b65710fddd82dfd439879ac092d061
permuted SHA-256            1a9abc6bdeeb915637950bdeccf1e994de0af6e154908f90282aa7d99a6cb708
restored SHA-256            6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933
non-vocabulary SHA-256      dc9c7be7569127194eaad52ded4567dd2322d0fc49268fbb7392a6fcdbb82c0e
verification-log SHA-256    fa58dff88befa3d0fb3a9f45a014ccf91e0cd4dc93d7b84fb80e90b69b799d12
```

The current verifier again passed all 64,000 rows and all complementary bytes;
the current inverse again passed whole-file `cmp`.

## Cross-format result

The original and directly permuted BF16 files were independently exported to
the native Q16.48 MGW format. The fresh exports passed `cmp` against the
corresponding artifacts from the earlier MGW-first path:

```text
original MGW SHA-256        7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
permuted MGW SHA-256        83c619833bc78115e1928095058165ab96c948bf5603597c48a7cc0d7c85dcc7
```

This establishes byte-for-byte commutativity for the tested checkpoint and
converter:

```text
export_Q16.48(permute_BF16(weights))
    == permute_Q16.48(export_Q16.48(weights))
```

No floating-point framework inference or performance claim is made by this
vocabulary-only record. The byte-identical permuted MGW is the artifact that
passed the 80/80 integer-runtime comparison. The separate all-axis BF16 record
contains a direct FP inference control.
