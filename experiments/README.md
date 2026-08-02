# Coordinate-permutation tools

This directory contains the internal-coordinate implementations that extend
the root vocabulary-only tools. Each component has fixture tests, prescribed-
axis verification, an inverse path, and a complete-model TinyLlama record.

- [`mlp_neuron_permutation/`](mlp_neuron_permutation/) — coordinated
  gate/up/down permutations, validated on MicroGPT fixtures and all 22
  TinyLlama SwiGLU layers.
- [`attention_head_permutation/`](attention_head_permutation/) — whole-head
  Q/K/V/O permutations with explicit GQA grouping constraints, validated on
  MicroGPT, synthetic GQA/MQA fixtures, and all 22 TinyLlama layers.
- [`hidden_channel_permutation/`](hidden_channel_permutation/) — one global
  residual-stream basis permutation compensated through every learned tensor,
  while leaving Q/K output coordinates and RoPE layout canonical; accepts
  keyed maps or a source-bound explicit order and includes a minimal
  two-coordinate transposition example.
- [`combined_coordinate_permutation/`](combined_coordinate_permutation/) —
  direct verification of the vocabulary + MLP + attention composition and the
  final four-map MGW artifact covering all 201 learned tensors.
- [`safetensors_coordinate_permutation/`](safetensors_coordinate_permutation/)
  — one-pass, dtype-preserving FP-to-FP implementation of the same all-axis
  composition, with a full BF16 inverse and FP inference control.
- [`systematic_mlp_layout/`](systematic_mlp_layout/) — derives explicit
  original/smooth/spread/random MLP-neuron orders for the complete small MGW
  fixture, verifies coordinated row/column movement, and runs the exact oracle.

These are known model symmetries. The repository claims auditable tooling and
validation evidence, not discovery of the algebra, encryption, or model
confidentiality. See [`PRIOR_ART.md`](PRIOR_ART.md) for the publication
boundary.
