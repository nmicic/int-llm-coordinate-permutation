# GQA-aware attention-head permutation

Status: validated component of the all-axis transformation. The algebra is a
known transformer symmetry; this implementation and its evidence are the scope
of the repository claim.

## Transformation

For ordinary multi-head attention, a whole head can move if the corresponding
row blocks of Q, K, and V move together and the same column block of the output
projection moves with them.

Grouped-query attention adds a constraint. Let `g` be a KV group, let `r` be a
Q head's position inside that group, and derive:

- a permutation `pi` over KV groups;
- an independent permutation `sigma_g` over Q heads inside each old group.

The old coordinates move as follows:

```text
old KV head g      -> new KV head pi(g)
old Q head (g, r)  -> new Q head (pi(g), sigma_g(r))
```

The tool applies those maps to:

```text
q_proj: row head blocks
k_proj: row head blocks
v_proj: row head blocks
o_proj: matching column head blocks
```

This preserves the runtime's Q-to-KV grouping. Coordinates inside each head are
not changed, so RoPE continues to use the same coordinate pairs and frequencies.
No runtime mapping is required.

All values remain stored Q16.48 `int64_t` bytes. The converter only moves
blocks; it performs no arithmetic on the weights. NumPy provides the chunked
full-model path, with a dependency-free fallback for small fixtures.

## Staged gates

### 1. Committed MicroGPT checkpoint

The 115,576-byte `source/model.mgw` has four attention heads of dimension 8.
The recorded test key moved all four heads and reordered all four
`[32,32]` Q/K/V/O matrices, or 32,768 bytes.

```text
original SHA-256       466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb
permuted SHA-256       a9a5d9412ecaaf0372675916b230fbf3d909459ca40e2d67a69f1fc80e145ac3
unchanged-byte SHA-256 c0ed5edcef3b40974649e23e47aac2f4b1f125998e453f0376bd16fc41d327fe
```

The inverse passed whole-file `cmp`. The exhaustive inference harness evaluated
all 27 starting tokens at all 8 positions and hashed all 5,832 logits. Original
and permuted checkpoints matched exactly:

```text
logits FNV-1a-64       1a0d733eab674a86
20 samples FNV-1a-64   f3b731da0b03b1f9
```

### 2. Llama-style GQA fixture

A two-layer fixture uses eight Q heads, two KV heads, and four Q heads per KV
group. Its fixed test vector swaps both KV groups in both layers and also
permutes Q heads independently inside each group.

The gate includes:

- prescribed block verification and byte-exact inverse conversion;
- complete exact-integer forward comparisons over causal sequences;
- a deterministic per-head 2-D rotary analogue;
- a single-KV-head/MQA edge case;
- a negative test that changes an unrelated norm byte;
- the dependency-free conversion and verification path.

### 3. Full TinyLlama Q16.48 checkpoint

TinyLlama has 32 Q heads, four KV heads, eight Q heads per KV group, head
dimension 64, and 22 layers. The full spike used an independent constrained map
for each layer:

```text
transformed tensors     88 (66 row permutations, 22 column permutations)
transformed bytes       1,660,944,384 (1.546875 GiB)
Q-head coordinates      704
moved Q heads           681
KV-head coordinates     88
moved KV heads          68
tool SHA-256            1a154c5f6890c223303fa9f42fae6472071254722cafc900e7c32c46041afd40
key SHA-256             61b77b9e093297ed3ac4ad8fcee099c5b5648c94b208664eeab92641f5d35ed2
original SHA-256        7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
permuted SHA-256        5d94dab29af975ecb29ee5c8825ba3b45ae44a84d1f675cff28d0fc5162c421d
restored SHA-256        7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
unchanged-byte SHA-256  595d96c588541448a98d1d7fdb3a2355165d675ddd7413104c958d646a8d272a
```

All 88 prescribed tensors passed. The inverse artifact passed `cmp` against
the complete original. The unchanged runtime used real GQA, RoPE, and KV
caching with no mapping sidecar, and passed the same four-prompt gate:

```text
TOTAL                    80/80
canonical output SHA-256 a887f7a8e27717d589dd9f3015c8a81fc9ab9544549ae5b5bd32cf693265985f
```

These are correctness records, not performance results. Single observed wall
times were 10.60 seconds for conversion, 8.49 seconds for structural
verification, 51.38 seconds for inference, and 10.87 seconds for inverse
conversion.

## Commands

```sh
python3 experiments/attention_head_permutation/attention_permutation.py \
  inspect source/model.mgw

python3 experiments/attention_head_permutation/attention_permutation.py \
  convert \
  --input source/model.mgw \
  --output toy.attention-permuted.mgw \
  --key-file experiments/attention_head_permutation/toy-test-key.txt

python3 experiments/attention_head_permutation/attention_permutation.py \
  verify \
  --input source/model.mgw \
  --output toy.attention-permuted.mgw \
  --key-file experiments/attention_head_permutation/toy-test-key.txt
```

Run the committed toy, GQA, MQA, inverse, tamper, and inference gates with:

```sh
python3 -m unittest -v test_attention_head_permutation
```

## Interpretation

Whole-head permutation is a known transformer symmetry; the algebra itself is
not claimed as novel. The useful engineering result is a constrained GQA-aware
converter and a bit-exact integer oracle over a real 22-layer model.

The compensating `o_proj` column permutation changes reduction order. A
floating-point implementation can therefore be mathematically equivalent
without being bit-identical. In the validated integer path, full-width integer
accumulation makes the reordered reduction exact within the supported numeric
range.

This transformation is not arbitrary channel scrambling: independently moving
coordinates inside Q/K heads would interact with RoPE pairs and frequencies.
A global residual-stream basis permutation is different: it can leave Q/K
output coordinates canonical and therefore leave RoPE untouched. That separate
experiment is now implemented in
[`../hidden_channel_permutation/`](../hidden_channel_permutation/) and composed
with this one in
[`../combined_coordinate_permutation/`](../combined_coordinate_permutation/).
