# Source provenance

The runtime under `source/` is derived from the public
[`nmicic/int-llm`](https://github.com/nmicic/int-llm) repository at:

```text
commit 1b80e024c5fadea955e3892578a36dbc80a8a0b5
```

A complete tree audit on 2026-07-31 compared every file tracked by that commit
with the copied snapshot. After the documentation correction described below,
exactly four upstream files differ:

| File | Baseline SHA-256 | Snapshot SHA-256 | Reason |
| --- | --- | --- | --- |
| `Makefile` | `2793a65c70169d713a97341085ff07ea68017f6f88bfba844dbc34d390749c7f` | `08b7661b78b65a8b3ac518799bb4de47e2b0b228346a64584f8c832a7155c0c1` | add `token_map.h` dependency, modification notice, and repository licensing header |
| `README.md` | `b99f8f51d843596683bdd60fef5acf1e69fcb317849c606a1572bbceade20605` | `d48ed6ba2733a6b5fc4595e3f2353cdf9ba0ff306ced11fc394aa794b21ddbc6` | add snapshot notice |
| `llama_int.c` | `b75a4ccbb20a96ed7d42e5f28c57ecf441308a9d8ea115ee37940ed4876d75bb` | `859cfcd0f4020680295442ef27f6f14cf5c7bd8febc7d49adce7acaa4096c682` | add token-map loading and logical/physical boundary translation |
| `FP_MATH.md` | `c5b5e4a768944e534b002d3a0ca6116d85d1fa4d2e9a42e597eebdd1e5071845` | `7df05ac0eaa1fd3d0e05c64239c4eebe817b0224ee86eebbd7903fdbd80c11d7` | correct stale `__int128` requirement to match the header's portable backend |

`source/token_map.h` is new in this experiment:

```text
SHA-256 144c998a5a8cc2c92841119741cb46b1e2a05a8330ae132d21f1d67bf0843f5e
```

Every other file tracked by the pinned upstream commit was byte-identical in
the audit. Except for the committed `source/model.mgw` unit-test fixture, local
binaries and generated MGW artifacts are ignored and are not part of this
provenance statement.

The copied runtime modification is limited to TPMAP loading and token-boundary
translation; it does not alter transformer arithmetic or tensor loading. The
internal MLP, attention, and residual-coordinate maps are baked into weights
by separate tools and require no additional runtime logic. Root-level and
all-axis verifiers test those two scopes independently in
[`RESULTS.md`](RESULTS.md).

## Post-validation licensing headers

Repository-owned source files carry a 2026 copyright notice and the
`Apache-2.0` SPDX identifier. Files copied unchanged under `source/` retain
their pinned upstream bytes and notices; their license is provided in
`source/LICENSE`. They were not rewritten merely to repeat a header.

The initial licensing pass changed only comments in the following hash-pinned
files. The MLP and hidden-coordinate tools later gained source-bound explicit
order support; their current hashes therefore also include those post-record
functional extensions. Frozen validation records continue to report the exact
pre-header files that were executed:

| File | Retained/pre-header SHA-256 | Current SHA-256 |
| --- | --- | --- |
| `token_permutation.py` | `e4c9d22b4dbdd8c17bda6fd9b75c41e9e0b65710fddd82dfd439879ac092d061` | `3747f2fe3458d04578340d6b9bd8307f8ba9616d36508bdc83fd7878e650b46f` |
| `compare_runs.py` | `27dd885e85aa175e16c19736a44844450aa17d4f0118531d703466623a6619bc` | `195ae483d3460908cbddce1d661a5d7a6994163051fac61fa89b1fda347fd607` |
| `safetensors_permutation.py` | `64ca34d90f58c5fe149f5e9728342c876d4adc163de80b3ab70b343584f3f94c` | `15a575920dd2eedd9d0aaed06e4fb5ffb45b1fb12da9dc2b573b9d5f387b66d7` |
| `experiments/mlp_neuron_permutation/mlp_permutation.py` | `2aec55c6bb2f9b7ddfc8f4e90f3a4c38cfdf668f281b89541bd9c845e7817210` | `14e3e8f3be4b3699d30c68c2e1e0cddddead292bdd5d5168e7b4e22f966ae569` |
| `experiments/attention_head_permutation/attention_permutation.py` | `1a154c5f6890c223303fa9f42fae6472071254722cafc900e7c32c46041afd40` | `6e9a295c5f546d9093c465057c89cb63ab0e179f3ca964a879dfed4a9f8f63b6` |
| `experiments/hidden_channel_permutation/hidden_permutation.py` | `0d858ba1ac6e8589e578d2b9dda5d8323d8ee08e9a323e6136d8a614351fc6f2` | `bce2faffc4072f7b683d27f14b4a27e2f345b4704bbd707684325b5ee40e9305` |
| `experiments/combined_coordinate_permutation/all_axis_verify.py` | `ace6cd0affa8cb83284b8263ba8b2f3c2e7270575a08640683a96d6459302c52` | `958d3065bc3406f28da55ab9635d97ec14ef119ca3fbea55fa0299f19bb4f5e8` |
| `experiments/safetensors_coordinate_permutation/all_axis_safetensors.py` | `4feb6c87595a3ecbf29f6e524a132fedf9c46d66f2352c05c401fc61eb6995ed` | `e21a467b6f57c31ac40112ea0494a62c5c33a2d69221dc5fb6a2dbe4cc15e67c` |
| `token_map.h` and `source/token_map.h` | `e324e097382e002802eebb4760f0b85924b1e351b3fe470ac9eb99755a1f1318` | `144c998a5a8cc2c92841119741cb46b1e2a05a8330ae132d21f1d67bf0843f5e` |
| `source/Makefile` | `05ecc3523ae7548e93c29dc751a8b8e1d9c5c9888a8a8e32d54edeaa4f970ce7` | `08b7661b78b65a8b3ac518799bb4de47e2b0b228346a64584f8c832a7155c0c1` |

The later explicit hidden-order generator is new repository-owned code and was
not part of the original 2026-08-01 TinyLlama run:

```text
experiments/hidden_channel_permutation/make_hidden_swap.py
SHA-256 bb6a36ea78d7dc8d708c0d1d8a8ca89379265902ef7109e81dba00aac943a0c2
```
