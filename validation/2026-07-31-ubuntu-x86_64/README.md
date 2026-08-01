# TinyLlama post-polish validation — 2026-07-31

## Environment

```text
OS:       Ubuntu 24.04, Linux 6.8.0, x86-64
Compiler: GCC 13.3.0
Python:   system Python 3
```

The hostname and remote access details are intentionally omitted; they are
irrelevant to the technical claim. The original model was read from tmpfs and
the generated models from ordinary local storage, so timings are retained only
as execution records, not as comparative performance evidence.

## Frozen inputs and code

```text
original MGW bytes      8,800,406,496
original MGW SHA-256    7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
reference tokens        4096d4e1b05ef56cef8d5d8c28904cc927350b564b56f080b02136bb22a56114
token_permutation.py    e4c9d22b4dbdd8c17bda6fd9b75c41e9e0b65710fddd82dfd439879ac092d061
compare_runs.py         27dd885e85aa175e16c19736a44844450aa17d4f0118531d703466623a6619bc
token_map.h             e324e097382e002802eebb4760f0b85924b1e351b3fe470ac9eb99755a1f1318
source/llama_int.c      859cfcd0f4020680295442ef27f6f14cf5c7bd8febc7d49adce7acaa4096c682
built llama_int         9f916bc93dd8a9dce62e24e997ff31951d6766a57fe838bedd51ea15fbec867b
```

The uploaded sources first passed `make test` (8 tests) and `make runtime`.

## Commands

Paths are shortened here without changing command semantics:

```sh
python3 token_permutation.py create-map \
  --vocab 32000 --key-file validation.key --output tinyllama.tpmap

python3 token_permutation.py convert-mgw \
  --input /mnt/ramdisk/tinyllama.mgw \
  --output tinyllama.permuted.mgw \
  --map tinyllama.tpmap

python3 token_permutation.py verify-mgw \
  --input /mnt/ramdisk/tinyllama.mgw \
  --output tinyllama.permuted.mgw \
  --map tinyllama.tpmap

python3 token_permutation.py convert-mgw --inverse \
  --input tinyllama.permuted.mgw \
  --output tinyllama.restored.mgw \
  --map tinyllama.tpmap

cmp /mnt/ramdisk/tinyllama.mgw tinyllama.restored.mgw

./source/llama_int /mnt/ramdisk/tinyllama.mgw \
  --native --ref-dir . --benchmark --profile

./source/llama_int tinyllama.permuted.mgw \
  --native --token-map tinyllama.tpmap \
  --ref-dir . --benchmark --profile

python3 compare_runs.py baseline.txt permuted.txt
```

## Artifact results

```text
key fingerprint         c3da6da58d53ac032f2d30907564c439
TPMAP SHA-256           246a9873f2804d65ecf7e39653e0508b4eaec61ba8af671ee168f332aed48c72
moved IDs               31,999/32,000
permuted MGW SHA-256    83c619833bc78115e1928095058165ab96c948bf5603597c48a7cc0d7c85dcc7
restored MGW SHA-256    7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
non-vocabulary SHA-256  d87c41251607fb2dd63b6fed4dd02ce257c7caab94ca0926cad3e6d4b50dd011
canonical output hash   a887f7a8e27717d589dd9f3015c8a81fc9ab9544549ae5b5bd32cf693265985f
```

All 32,000 embedding rows and all 32,000 output-head rows passed. The inverse
artifact matched the original under `cmp`. Both inference runs passed 80/80,
and the hardened comparator returned `MATCH` only after finding every required
prompt, total, and perfect-match marker.

## Retained transcript hashes

```text
baseline.txt            a5c31efd148a2922fc9b5baebe3b9e1be8f1681ac9ec0454f5782ba442c41d94
permuted.txt            2d6af9f6cbc92a8ec64e63584a95c6c25b2b279d38f27ce0c74d185813f2852e
baseline-time.txt       0043f371e7a2dd3f964de8ab0b1d71fc603b6c5656fd988ef0f7de9706747e8e
permuted-time.txt       f6650c0d5aa98c9dabefd65667c7efafb77322017c3acd4e86ed4efe976f8e14
reference_tokens.txt    4096d4e1b05ef56cef8d5d8c28904cc927350b564b56f080b02136bb22a56114
```

The differing complete-log hashes are expected because paths, the explicit
token-map banner, and timing data differ. `compare_runs.py` selects the
deterministic result lines; both selected streams hash to the same canonical
value shown above.
