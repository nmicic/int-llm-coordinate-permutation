# Validation records

This directory retains small, sanitized evidence from complete-model runs.
Large MGW/SafeTensors files, key material, TPMAP sidecars, and executable
binaries are not committed.

The code hashes inside these frozen records identify the files used during
each run. Some current files differ only by later copyright/SPDX comments;
[`SOURCE_PROVENANCE.md`](../SOURCE_PROVENANCE.md) records that mapping.

- [`2026-07-31-ubuntu-x86_64/`](2026-07-31-ubuntu-x86_64/) — fresh
  vocabulary-only Q16.48 TinyLlama conversion, inverse round trip, and 80/80
  inference comparison.
- [`2026-08-01-ubuntu-x86_64-fp/`](2026-08-01-ubuntu-x86_64-fp/) — BF16
  vocabulary-only direct permutation, recorded-tool revalidation, inverse round
  trip, and byte-identical cross-format comparison.
- [`2026-08-01-ubuntu-x86_64-all-axis-mgw/`](2026-08-01-ubuntu-x86_64-all-axis-mgw/)
  — direct prescribed-axis verification and 80/80 inference for the composed
  Q16.48 model.
- [`2026-08-01-ubuntu-x86_64-all-axis-fp/`](2026-08-01-ubuntu-x86_64-all-axis-fp/)
  — one-pass BF16 all-axis transformation, byte-exact inverse, and
  drift-reporting FP inference control.
- [`2026-08-02-ubuntu-x86_64-hidden-random/`](2026-08-02-ubuntu-x86_64-hidden-random/)
  — 10,000 composed random hidden-coordinate transpositions on Q16.48
  TinyLlama, all 201 learned tensors verified, byte-exact inverse, and 80/80
  inference comparison.
