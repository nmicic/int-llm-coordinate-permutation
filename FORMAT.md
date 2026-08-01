# TPMAP1 format

TPMAP1 is the experimental little-endian sidecar used by this repository. It
stores a complete vocabulary permutation and its inverse; it is not a key
derivation or encryption format. A map may be generated from a key or from an
explicit row order.

TPMAP1 covers only the vocabulary namespace. The all-axis tools derive MLP,
attention-head, and residual-basis maps independently from separate key files
and the recognized model layout; those internal maps are not serialized here.

## Binary layout

| Offset | Size | Field |
| ---: | ---: | --- |
| 0 | 8 | ASCII magic `TPMAP1\0\0` |
| 8 | 4 | version, little-endian `uint32`, currently `1` |
| 12 | 4 | vocabulary size `V`, little-endian `uint32` |
| 16 | 16 | map-source ID; keyed maps use the first 16 bytes of `SHA256(key_bytes)` |
| 32 | 32 | SHA-256 of the complete array payload |
| 64 | `4V` | `old_to_new[V]`, little-endian `uint32` values |
| `64 + 4V` | `4V` | `new_to_old[V]`, little-endian `uint32` values |

The exact file size is `64 + 8V` bytes. For TinyLlama's 32,000-token
vocabulary, this is 256,064 bytes.

## Required invariants

For every logical/original ID `i`:

```text
0 <= old_to_new[i] < V
new_to_old[old_to_new[i]] == i
```

Every model ID occurs exactly once. Readers in this repository reject wrong
magic/version/size, vocabulary mismatch, payload-digest mismatch, out-of-range
entries, collisions, inverse mismatches, truncation, and trailing bytes.

The payload SHA-256 is an accidental-corruption check only. It is stored beside
the payload and therefore provides no authenticity against an attacker who can
replace the file.

## Explicit order input

`explicit_token_map.py` accepts a versioned JSON object:

```json
{
  "format": "int-llm-token-order-v1",
  "new_to_old": [2, 0, 3, 1]
}
```

Array position `j` is the new physical row and its value is the original
logical row stored there. The array length must equal `V`; every integer in
`[0, V)` must occur exactly once. Unknown fields, non-integers, wrong lengths,
duplicates, and out-of-range values are rejected.

For an explicit map, the 16-byte map-source ID is a domain-separated SHA-256
fingerprint of `V` and the canonical little-endian `new_to_old` array. It
identifies the order but does not authenticate it.

Existing converter and runtime diagnostics retain the legacy label `key id`
for this header field. For an explicit map, that displayed value is the order
fingerprint, not a key identifier.

## Model transformation

For each vocabulary-facing matrix with `V` rows:

```text
permuted[old_to_new[i]] = original[i]
```

Inverse conversion copies in the other direction:

```text
restored[i] = permuted[old_to_new[i]]
```

Rows are copied as opaque bytes. The MGW implementation expects Q16.48
`int64_t` rows; the SafeTensors implementation preserves the checkpoint's
stored dtype. The identity itself is independent of element dtype.

## Stability

TPMAP1 is a research format, not a promised long-term public interchange
contract. The committed test vector fixes version 1's current key-to-map output,
and explicit-order tests cover its second input path, so accidental generator
drift is detected within this repository.
