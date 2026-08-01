# Contributing

Focused fixes, portability improvements, negative tests, and independently
reproducible validation records are welcome.

Before proposing a change, run:

```sh
make test
make runtime
```

Changes to map generation must either preserve the committed TPMAP1 test vector
or introduce an explicitly versioned format. Conversion and runtime changes
should include a small fixture test; complete-model claims also need a
hash-pinned record.

Keep these evidence dimensions separate:

- correct permutation and inverse-map structure;
- exact prescribed row, column, block, or vector placement;
- byte identity of metadata and regions outside the declared scope;
- byte-exact inverse conversion;
- exact integer execution equivalence;
- quantitative floating-point drift comparison;
- model-quality measurements; and
- controlled performance measurements.

Passing token outputs do not by themselves prove structural identity. A
byte-exact checkpoint inverse does not imply bit-identical FP inference when
column order changes. A single timing run does not support a performance
claim.

Do not commit secret or complete-model validation keys, TPMAP sidecars,
generated binaries, private host details, third-party weights, or generated
model artifacts. The explicitly public `toy-test-key.txt` files under
`experiments/` are deterministic fixture inputs; `source/model.mgw` is the only
committed model-file exception. Do not describe these transformations as
encryption or privacy protection; [`SECURITY.md`](SECURITY.md) defines the
boundary.

New repository-owned source files should carry:

```text
Copyright 2026 Nenad Mićić
SPDX-License-Identifier: Apache-2.0
```

Preserve byte-pinned files copied under `source/` unless a functional change is
required. Any such change must be recorded in
[`SOURCE_PROVENANCE.md`](SOURCE_PROVENANCE.md); do not bulk-edit the upstream
snapshot solely to duplicate licensing comments.
