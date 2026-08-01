# Combined coordinate-permutation experiment

Status: validated composition. The strongest artifact combines
four independent coordinate symmetries—vocabulary rows, MLP neurons, GQA-aware
attention heads, and the global residual basis—and transforms every learned
TinyLlama tensor. It is an equivalent model representation, not encryption or
model confidentiality.

## Which axes move

The first composition covered three disjoint tensor sets:

| Coordinate symmetry | Tensors | Bytes in scope |
|---|---:|---:|
| Vocabulary rows | 2 | 1,048,576,000 |
| MLP intermediate neurons | 66 | 6,090,129,408 |
| Attention heads | 88 | 1,660,944,384 |
| **Three-way union** | **156** | **8,799,649,792** |

That is 99.991401% of the complete 8,800,406,496-byte checkpoint. The later
global residual permutation supplies the remaining learned axes, including all
norm vectors. In the final artifact, matrices carry both applicable maps:

| Tensor family | Row axis | Column axis |
|---|---|---|
| token embedding / output head | vocabulary | residual hidden |
| Q projection | Q head | residual hidden |
| K/V projections | KV head | residual hidden |
| attention O projection | residual hidden | Q head |
| MLP gate/up projections | intermediate neuron | residual hidden |
| MLP down projection | residual hidden | intermediate neuron |
| learned norm vectors | residual hidden entries | — |

Q/K output coordinates remain canonical inside each moved head. The residual
basis transformation therefore does not alter RoPE coordinates.

## Intermediate three-way artifact

The initial artifact was produced and independently checked in three stages:

```text
original
  -> MLP-neuron permutation
  -> attention-head permutation
  -> vocabulary-row permutation
```

```text
original SHA-256               7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
MLP-permuted SHA-256           da2ba426d473365b1d4c85dff04db9b9b3d5839aff5ed3ac0ffb45b20b7cd8a3
MLP+attention SHA-256          c86f4d10c0e72d563ca12fa6874614953d9e1a1a6bca9590db46454e540088f5
three-way SHA-256              1e9db2080c7bb5685c6a6f9f4d310ce0eeaf4a2be616a3175e29c2575c1ee13f
unchanged-byte SHA-256         9178f35c7bdd015acf37565d7c34507b735cd7b1f19c6213287f101c63438fbc
direct verifier SHA-256        ebb4296137f0e58fe0026cc8b117a830600356bf91fcca25e16051a128474c70
verification log SHA-256       27cfd2bcec38aed18ed7fa8f62f8daa754ee73dd495ec2596fc641ed7fb711a5
```

With the vocabulary TPMAP supplied only at tokenization, sampling, and decoding
boundaries, the unchanged runtime passed all reference cases exactly:

```text
TOTAL                           80/80
canonical output SHA-256        a887f7a8e27717d589dd9f3015c8a81fc9ab9544549ae5b5bd32cf693265985f
complete inference-log SHA-256  08893ebd00b91b00805c0b6bc3ef4827baa1ec2d3895afd7a6eda6b5e579111e
```

## Strongest all-axis artifact

The fourth stage applies the global residual map to the three-way model:

```text
original
  -> MLP-neuron axes
  -> GQA attention-head axes
  -> vocabulary axes
  -> global residual hidden axes
```

`all_axis_verify.py` reconstructs the row and column source map for every
matrix and compares the final artifact directly with the original. It does not
merely compare each sequential intermediate.

```text
transformed learned tensors    201/201
all learned-weight bytes       8,800,387,072
non-weight format bytes        19,424
learned-weight/file ratio     99.999779%
non-fixed-axis scope           8,800,296,960 bytes (99.998755%)
original SHA-256               7e8218d7f79a784f9d1868140fb16c3b9f5fbc45c19fb5c807ddcba5b41e32a8
all-axis SHA-256               cdf130d976a295fb5377a4dd3912fc83ed9f4b8fb160f335a189f7d53156df4b
non-weight SHA-256             09c2289fad6133dee26acd63292ca215ffc7e729fe56fafb18591ffb528207f2
direct verifier SHA-256        ace6cd0affa8cb83284b8263ba8b2f3c2e7270575a08640683a96d6459302c52
verification log SHA-256       89d7eb92d068c39c6ad2cc6295af1d4d5289c208b2f32f7bbe4dbc81df1d6220
```

The independently retained keys/maps are:

```text
TPMAP SHA-256                  246a9873f2804d65ecf7e39653e0508b4eaec61ba8af671ee168f332aed48c72
MLP key SHA-256                ffcdba10390ff46e72aebb0264d73f2a52721c15e1d9b7ef212cae1a405f43d3
attention key SHA-256          61b77b9e093297ed3ac4ad8fcee099c5b5648c94b208664eeab92641f5d35ed2
hidden key SHA-256             8a7dcdcf038eb15f6188314087a48ca92bec7ae8af824974e314fc00bc2926ef
```

The final model again passed the unchanged runtime with only the vocabulary map
at the external boundary; the three internal maps are fully baked into the
weights:

```text
TOTAL                           80/80
canonical output SHA-256        a887f7a8e27717d589dd9f3015c8a81fc9ab9544549ae5b5bd32cf693265985f
complete inference-log SHA-256  0a94670727c29832585bbe313f1f2480a80dd6577626858230fa880872a03db0
```

Direct verification took 12.47 seconds and the inference gate took 52.38
seconds in these single recorded runs. They are correctness records, not
performance results.

## Local verifier gates

The committed tests include a two-layer GQA fixture. They verify the three-way
artifact and then the all-axis artifact directly, evaluate mapped-token input
and output equivalence, reject unrelated metadata changes, and exercise the
dependency-free verifier path:

```sh
python3 -m unittest -v test_combined_coordinate_permutation
```

Build a full MGW artifact in the validated stage order:

```sh
python3 experiments/mlp_neuron_permutation/mlp_permutation.py convert \
  --input original.mgw --output step1-mlp.mgw \
  --key-file mlp-key.bin

python3 experiments/attention_head_permutation/attention_permutation.py convert \
  --input step1-mlp.mgw --output step2-attention.mgw \
  --key-file attention-key.bin

python3 token_permutation.py convert-mgw \
  --input step2-attention.mgw --output step3-vocabulary.mgw \
  --map token.tpmap

python3 experiments/hidden_channel_permutation/hidden_permutation.py convert \
  --input step3-vocabulary.mgw --output all-axis.mgw \
  --key-file hidden-key.bin
```

The direct final verifier is invoked as:

```sh
python3 experiments/combined_coordinate_permutation/all_axis_verify.py \
  --source original.mgw \
  --combined all-axis.mgw \
  --map token.tpmap \
  --mlp-key-file mlp-key.bin \
  --attention-key-file attention-key.bin \
  --hidden-key-file hidden-key.bin
```

## Interpretation and limits

This broad coverage comes from composing known structured symmetries. “Every
learned tensor is transformed” does not mean every stored byte changes: random
maps can have fixed coordinates, and different coordinates can contain equal
values. The 19,424 MGW header, configuration, index, and alignment bytes are
not weights; the verifier requires them to remain byte-identical. Verification
therefore covers the complete file even though only learned-weight bytes are
transformation targets.

Each component converter passed an exact inverse gate independently, and the
all-axis verifier proved the complete final coordinate mapping directly. A
second 8.8 GB artifact for reversing the entire composed chain was not retained.

The MGW artifact is built through sequential component tools rather than a
one-pass converter. Its exact claim is keyed, functionally equivalent layouts
with a bit-exact integer oracle—not secrecy or a new symmetry theorem.

The one-pass FP-to-FP implementation in
[`../safetensors_coordinate_permutation/`](../safetensors_coordinate_permutation/)
now applies the same four map families directly to all 201 BF16 SafeTensors
weights without any INT conversion.
