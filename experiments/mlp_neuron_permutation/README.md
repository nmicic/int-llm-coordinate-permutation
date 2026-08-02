# MLP-neuron permutation

Status: validated component of the all-axis transformation. The algebra is a
known network symmetry; this implementation and its evidence are the scope of
the repository claim.

## Transformation

For each layer, derive an independent permutation `P` over the intermediate MLP
neurons. For MicroGPT:

```text
new_fc1[P(i), :] = old_fc1[i, :]
new_fc2[:, P(i)] = old_fc2[:, i]
```

For a Llama-family SwiGLU layer:

```text
new_gate[P(i), :] = old_gate[i, :]
new_up[P(i), :]   = old_up[i, :]
new_down[:, P(i)] = old_down[:, i]
```

ReLU, SiLU, and elementwise multiplication commute with this coordinate
relabeling. The compensated output projection removes the permutation before
the residual connection. No runtime mapping is required.

The converter moves stored Q16.48 `int64_t` values without arithmetic. NumPy is
used when available for chunked full-model row/column movement; a
dependency-free fallback covers small fixtures.

## Staged gates

### 1. Committed MicroGPT checkpoint

The 115,576-byte `source/model.mgw` has one `[128,32]` `mlp_fc1` and one
`[32,128]` `mlp_fc2`. The spike reordered 65,536 bytes and moved 127/128
neurons for the recorded test key.

```text
original SHA-256       466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb
permuted SHA-256       74e8f6392fc736ed138b0e78382ac7459eb76e18f403d802356848e03c976949
unchanged-byte SHA-256 a27ca455580538851db2c4133bfd39ddc529af8a56ed1729b8bb3821da36298a
```

The inverse passed whole-file `cmp`. An inference harness evaluated all 27
starting tokens across all 8 positions and hashed all 5,832 resulting logits.
Original and permuted models matched exactly:

```text
logits FNV-1a-64       1a0d733eab674a86
20 samples FNV-1a-64   f3b731da0b03b1f9
```

### 2. Llama-style fixture

A two-layer fixture with coordinated gate/up/down tensors passed structural
verification, exact inverse conversion, several complete integer forward
comparisons, and a negative test that changed an unrelated attention byte.

### 3. Full TinyLlama Q16.48 checkpoint

The full gate used the same 8,800,406,496-byte checkpoint and runtime as the
token experiment. It applied independent 5,632-neuron permutations to all 22
SwiGLU layers:

```text
transformed tensors     66 (44 row permutations, 22 column permutations)
transformed bytes       6,090,129,408 (5.671875 GiB)
neuron coordinates      123,904
moved coordinates       123,877
original SHA-256        7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
permuted SHA-256        da2ba426d473365b1d4c85dff04db9b9b3d5839aff5ed3ac0ffb45b20b7cd8a3
restored SHA-256        7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
unchanged-byte SHA-256  a2939197711d9ceb8b48f542a600970ff6967d5995a447857bf896e1c0f2e5c4
```

All prescribed rows and columns passed. The inverse artifact passed `cmp`
against the complete original model. The unchanged runtime, with no mapping
sidecar, passed the same four-prompt gate:

```text
TOTAL                   80/80
canonical output SHA-256 a887f7a8e27717d589dd9f3015c8a81fc9ab9544549ae5b5bd32cf693265985f
```

These are correctness records, not performance results. Single observed wall
times were 19.86 seconds for conversion, 5.56 seconds for structural
verification, 52.50 seconds for inference, and 16.21 seconds for inverse
conversion.

## Commands

```sh
python3 experiments/mlp_neuron_permutation/mlp_permutation.py \
  inspect source/model.mgw

python3 experiments/mlp_neuron_permutation/mlp_permutation.py convert \
  --input source/model.mgw \
  --output toy.mlp-permuted.mgw \
  --key-file experiments/mlp_neuron_permutation/toy-test-key.txt

python3 experiments/mlp_neuron_permutation/mlp_permutation.py verify \
  --input source/model.mgw \
  --output toy.mlp-permuted.mgw \
  --key-file experiments/mlp_neuron_permutation/toy-test-key.txt
```

For a prescribed physical order, replace `--key-file` with
`--permutation-file`. The JSON uses
`new_to_old[new_physical_neuron] = old_neuron`, is bound to the source model
SHA-256, and must provide a complete bijection for every recognized layer:

```json
{
  "format": "int-llm-mlp-order-v1",
  "source_sha256": "<64 lowercase hex digits>",
  "layers": [
    {
      "family": "microgpt",
      "layer": 0,
      "intermediate_dim": 128,
      "new_to_old": [0, 1, 2]
    }
  ]
}
```

The abbreviated array above is illustrative; an actual file must contain all
128 IDs exactly once. The optional top-level `metadata` object can retain the
profile definition and scores without affecting conversion. See
[`../systematic_mlp_layout/`](../systematic_mlp_layout/) for a deterministic
generator and complete four-layout exactness gate.

Run the committed toy, Llama-style, inverse, tamper, and inference gates with:

```sh
python3 -m unittest -v test_mlp_neuron_permutation
```

## Interpretation

MLP-neuron permutation is a known network symmetry; the algebra itself is not
claimed as novel. The useful result is that the integer-native checkpoint acts
as a bit-exact oracle for a large internal coordinate transformation, including
column permutations that reorder dot-product terms.

The distinct GQA-aware attention-head and global residual-basis experiments are
now implemented separately in
[`../attention_head_permutation/`](../attention_head_permutation/) and
[`../hidden_channel_permutation/`](../hidden_channel_permutation/). Their
strongest four-way composition is verified in
[`../combined_coordinate_permutation/`](../combined_coordinate_permutation/).
