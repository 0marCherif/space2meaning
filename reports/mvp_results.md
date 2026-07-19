# Space-to-Meaning: MVP results

## Executive result

The pilot supports the point-stability hypothesis strongly and the
direction-consistency hypothesis selectively.

For continuous points only, after removing malformed generations, descriptions
of the same point had mean cosine similarity **0.808**, compared with **0.525**
between different points: a gap of **+0.283**. This effect appears for every
continuous-point family tested and does not depend on real token embeddings.

Two lexical directions also produced semantic displacements that aligned across
independent anchors substantially more than displacements from different
directions. The `small → large` direction reached **0.125** mean delta cosine
(95% bootstrap CI **[0.087, 0.167]**), and `cold → hot` reached **0.181**
([**0.146, 0.216**]), against an inter-direction baseline of **0.025**
([**0.019, 0.031**]). By contrast, the average of these two offsets and a random
direction did not exceed baseline.

The result is therefore not “all directions have a stable linguistic meaning.”
It is the more interesting selective finding that some simple lexical offsets
induce reproducible semantic changes across unrelated continuous anchors, while
other equally scaled directions do not.

## Experimental setup

- Subject model: `Qwen/Qwen3-8B`, BF16, frozen, thinking disabled.
- Hardware: NVIDIA A100-SXM4 80 GB.
- Input embedding space: 151,936 tokens × 4,096 dimensions.
- Intervention: replace the unique `X` lookup embedding before layer 1.
- Integrity check: substituting the exact embedding of `small` produced a
  maximum absolute logit difference of **0.0** from a native `small` token.
- Point stability: 24 points × 8 stochastic generations = 192 descriptions.
- Point types: random sphere, empirical diagonal Gaussian, interpolation,
  extrapolation, and four real-token sanity checks.
- Trajectories: 10 anchors × 4 directions × 5 alpha positions × 3 generations
  = 600 descriptions.
- Alpha values: `[-0.5, -0.25, 0, 0.25, 0.5]`.
- Semantic encoder: `BAAI/bge-m3`.
- Natural-language analysis: 40 per-trajectory reports and four
  per-direction syntheses produced by the subject model.

The complete run is stored in
`runs/20260719T120956Z_pilot/`, including configurations, vectors, raw texts,
reports, embeddings, pairwise values, metrics and figures.

## H1: reproducibility of continuous points

### Main comparison

| Scope | Intra-point cosine | Inter-point cosine | Gap |
|---|---:|---:|---:|
| All valid points | 0.839 | 0.540 | +0.299 |
| Valid continuous points only | 0.808 | 0.525 | +0.283 |
| All outputs, including malformed | 0.817 | 0.533 | +0.283 |

The valid continuous comparison uses 410 intra-point pairs and 7,093
inter-point pairs. Its bootstrap intervals do not overlap:

- intra-point: [0.791, 0.824];
- inter-point: [0.523, 0.527].

### By point family

Using all outputs within each family:

| Point family | Intra-point | Inter-point | Gap |
|---|---:|---:|---:|
| Random sphere | 0.702 | 0.546 | +0.156 |
| Empirical diagonal Gaussian | 0.744 | 0.533 | +0.211 |
| Interpolation | 0.947 | 0.553 | +0.395 |
| Extrapolation | 0.958 | 0.487 | +0.471 |
| Real token sanity checks | 0.953 | 0.687 | +0.266 |

The stability is not restricted to vocabulary points. Interpolated and
extrapolated points were especially reproducible in this sample. Random-sphere
points were noisier but still clearly above their between-point baseline.

### Scale probe

A separate 90-generation probe applied multipliers `0.5`, `1.0`, and `2.0` to
the same six continuous points. All scales retained a positive stability gap:

| Input-vector multiplier | Intra-point | Inter-point | Gap |
|---|---:|---:|---:|
| 0.5 | 0.770 | 0.506 | +0.264 |
| 1.0 | 0.725 | 0.528 | +0.196 |
| 2.0 | 0.792 | 0.501 | +0.291 |

The relationship is non-monotonic in this small sample: the native-scale
condition was least separated, while doubling the vector was most separated.
This confirms the literature’s warning that scale is not a neutral
hyperparameter, but also shows that the point-stability effect is not confined
to one narrowly tuned norm.

### Output quality

About 19.3% of stability generations and 27.3% of trajectory generations were
flagged as malformed because they were very short or leaked special strings
such as `</think>` or `<tool_call>`. The primary valid-only result remains
stronger after filtering, so repeated malformed strings do not explain H1.
Future runs should use a prompt/template less vulnerable to special-token
attractors and report both raw and valid-only analyses.

## H2: consistency of directions

Semantic deltas were computed between adjacent alpha positions after averaging
the valid repeated descriptions at each position. Pairwise cosine similarity
was then measured between deltas from different anchors.

| Direction | Meaning used to construct it | Mean delta cosine | 95% CI | Gap vs baseline |
|---|---|---:|---:|---:|
| `d000` | `small → large` | 0.125 | [0.087, 0.167] | +0.100 |
| `d001` | `cold → hot` | 0.181 | [0.146, 0.216] | +0.156 |
| `d002` | mean of `d000` and `d001` | 0.016 | [-0.009, 0.039] | -0.009 |
| `d003` | random, norm-matched | 0.012 | [-0.010, 0.034] | -0.013 |
| Baseline | pairs from different directions | 0.025 | [0.019, 0.031] | — |

The two individual lexical offsets show cross-anchor structure. Their averaged
direction does not, which warns against assuming that semantically plausible
vector composition remains interpretable. The random direction behaves as a
useful negative comparison.

## Natural-language direction reports

The subject model produced fluent reports and no report was flagged malformed.
Full-report similarities were high for both same and different directions
because every report reused the same analytical structure. Restricting the
comparison to the final `Transformation:` sentence reduced this boilerplate:

- inter-direction mean: 0.696;
- `small → large`: 0.693;
- `cold → hot`: 0.713;
- averaged lexical direction: 0.717;
- random direction: 0.667.

This report-level signal is weak and does not cleanly reproduce the geometric
metric. In particular, the model often describes changes in “linguistic
coherence” rather than a direct size or temperature axis. The generated
synthesis for `cold → hot` describes a shift toward more coherent standard
vocabulary, while its individual trajectories sometimes mention literal heat,
slang, or concreteness. Therefore, the current LLM reports are useful
qualitative evidence but are not yet a reliable standalone decoder of the
direction.

## Model-selection finding

Gemma 4 12B Unified loaded successfully, but it was unsuitable for a clean
initial-embedding-only intervention because it uses Per-Layer Embeddings that
reintroduce the placeholder token identity throughout the network. Replacing
`X` by the exact main embedding of `small` failed to reproduce `small`.

Gemma 3 12B IT has the desired architecture but was inaccessible from this host
because its Hugging Face repository is gated. Qwen3-8B was selected as a public
standard-embedding architecture, and exact native-token equivalence was
verified before collecting data.

## What the pilot establishes

1. A frozen LLM can assign substantially reproducible textual characterizations
   to sampled continuous input-space points under stochastic decoding.
2. This reproducibility survives removal of real tokens and malformed outputs.
3. Some lexical input-embedding offsets generate aligned semantic changes
   across unrelated anchors.
4. Direction consistency is selective: averaging plausible offsets or choosing
   a random direction does not produce the same effect.
5. Long natural-language transformation reports remain more generic and less
   discriminative than sentence-embedding deltas.

## What it does not establish

- that every point has a unique or faithful semantic meaning;
- that the descriptions expose a causal internal concept;
- that the effect generalizes to other models, prompts, languages or scales;
- that arbitrary directions can always be verbalized;
- that report similarity is independent of the reporting template.

## Highest-value follow-ups

1. Replicate H1 with a second prompt template and a second standard-embedding
   model.
2. Test several independent examples of the same relation, such as multiple
   antonym or scalar pairs, instead of averaging unrelated offsets.
3. Vary direction scale systematically while keeping anchors fixed.
4. Generate shorter, schema-constrained transformation statements to suppress
   report boilerplate.
5. Use held-out lexical relations where the expected transformation is known,
   while retaining random directions as negative comparisons.
