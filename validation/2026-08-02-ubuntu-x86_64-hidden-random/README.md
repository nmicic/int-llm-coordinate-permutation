# TinyLlama random hidden-coordinate validation — 2026-08-02

## Scope

This record tests an explicit global residual-basis order produced by 10,000
deterministic random coordinate transpositions. The transpositions were
composed in memory into one final `new_to_old` bijection; the 8.8 GB checkpoint
was transformed once, not rewritten 10,000 times.

The test used TinyLlama-1.1B-Chat-v1.0 in Q16.48 MGW format on Ubuntu 24.04
x86-64. Timings are omitted because this was a correctness run, not a
performance benchmark. Large generated checkpoints and access paths are not
committed.

## Frozen code and inputs

```text
original MGW bytes          8,800,406,496
original MGW SHA-256        7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
hidden_permutation.py       bce2faffc4072f7b683d27f14b4a27e2f345b4704bbd707684325b5ee40e9305
make_hidden_swap.py         bb6a36ea78d7dc8d708c0d1d8a8ca89379265902ef7109e81dba00aac943a0c2
random transpositions       10,000
seed                        tinyllama-hidden-random-2026-08-02
seed SHA-256                8dd5a0e933416e49c6e7e2089e67ebb5f392f45f358a23e53c39a7e2495b894d
explicit-order SHA-256      11023f2a31ad9142ae8655a7cbeeb7c6646cba5dbf494f7abc4dc844b117a45a
```

The final explicit order moved 2,046 of 2,048 hidden coordinates. A coordinate
can remain fixed because random transpositions may revisit or cancel earlier
moves.

## Structural and inverse result

The source-bound explicit-order loader accepted the map. The converter applied
the final global basis to all learned tensors:

```text
input-column tensors        112
output-row tensors          44
norm/vector tensors         45
learned tensors             201/201
learned-weight bytes        8,800,387,072
non-weight bytes            19,424
transformed MGW SHA-256     23abeccc3824ca521d732f40c8888e6e1dfd9913a2bf3b47f2eaaeb1f0c75b42
unchanged bytes SHA-256     09c2289fad6133dee26acd63292ca215ffc7e729fe56fafb18591ffb528207f2
verification PASS lines     202
verification-log SHA-256    45be6784dbfdcf3b9d0d0f34773004fcf8dc2874337109300478f6f76598cd3f
```

The 202 verifier lines are 201 prescribed tensor-axis checks plus one complete
unchanged-byte complement check. Applying the inverse with the same explicit
order restored the original complete-file SHA-256, and whole-file `cmp`
returned zero.

## Integer inference result

The unchanged Q16.48 runtime required no hidden-coordinate sidecar. Its
four-prompt reference gate produced:

```text
france_capital              20/20
story_beginning             20/20
simple_math                 20/20
meaning_of_life             20/20
TOTAL                       80/80
canonical output SHA-256    a887f7a8e27717d589dd9f3015c8a81fc9ab9544549ae5b5bd32cf693265985f
inference-log SHA-256       7a29414d8e8a529882c1e48ff270a9e033fe4f228b45f719e3baf37ef5e505d2
```

The hardened comparator returned `MATCH` against the retained original-model
baseline.
