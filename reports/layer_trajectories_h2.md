# H2 at deeper injection layers (Qwen3-8B)

## Setup

Same experiment as the pilot H2 (word-meaning prompt, 10 anchors × 4 directions ×
5 alphas × 3 generations = 600 descriptions per layer), but the vector replacing `X`
is injected into the residual stream before decoder block 10, 20, or 30 instead of
after the embedding lookup (`trajectories.layer_index`).

- Configs: `configs/trajectory_layer{10,20,30}.yaml`; driver: `scripts/run_layer_trajectories.sh`.
- Anchors and directions are bit-identical to the pilot (same seed; verified `max |diff| = 0`).
- Vectors are injected **raw** (embedding scale, no norm matching).
- Generation is batched (60 sequences per call, `trajectories.batch_size`), so the
  sampling RNG stream differs from the pilot's one-at-a-time runs.
- Runs: `runs/*_trajectory_layer{10,20,30}/`.

## Result: mean cross-anchor semantic-delta cosine

| Direction | Layer 0 (pilot) | Layer 10 | Layer 20 | Layer 30 |
|---|---:|---:|---:|---:|
| `small → large` | **0.125** [0.087, 0.167] | -0.017 [-0.041, 0.009] | 0.084 [0.042, 0.128] | 0.016 [-0.014, 0.045] |
| `cold → hot` | **0.181** [0.146, 0.216] | 0.015 [-0.011, 0.041] | 0.019 [-0.027, 0.068] | 0.013 [-0.011, 0.034] |
| mean of both | 0.016 | 0.019 | -0.004 | 0.012 |
| random | 0.012 | 0.005 | -0.012 | 0.044 [0.017, 0.071] |
| inter-direction baseline | 0.025 | 0.010 | 0.005 | -0.007 |

(95% bootstrap CIs, 2000 resamples. Layer 0 uses valid outputs only; layers 10-30
had 0% malformed outputs, so all 600 texts are used and pair counts are larger.)

## Interpretation

- The pilot's effect is **not reproduced** at layer 10 or 30; both lexical directions are
  indistinguishable from baseline.
- Layer 20 `small → large` is above baseline (0.084), but `cold → hot` is not, and the
  random control at layer 30 reaches 0.044 (above its baseline). With 12 direction × layer
  cells, one or two nominal exceedances are within what noise produces; this is not
  convincing evidence of a direction signal at depth.
- The descriptions explain why. The injected vector is largely ignored and the model
  describes the surrounding prompt:
  - layer 10: the quoted "word" is usually `meaning`, `what`, `the`, `is`, ...;
  - layer 20: `what` or `meaning` in 471/600 outputs;
  - layer 30: the quoted word is the literal `X` in 600/600 outputs.
- This agrees with `reports/layer_points_discovery.md`: an embedding-scale point
  moved unchanged into a later residual stream does not keep its meaning.

## Caveats

- Injection happens only at the pre-block boundary at the prefill step. Blocks before
  layer L still processed the original `X` token, and their keys/values at that position
  remain in the cache. The model can therefore still "see" `X`, which likely explains the
  layer-30 outputs.
- Raw embedding-scale vectors are small relative to residual-stream norms at these depths.
  Norm-matching to the placeholder's residual norm (as `layer_patchscope` does) has not been tried.
- One model, one prompt, one seed. Sampling streams differ from the pilot because of batching.

## Follow-up: why layer 30 says "X", and additive injection

Diagnostics on one prompt (greedy decoding):

- Residual norm at the `X` position: 1.7 (embedding), 55 (pre-block 10), 110 (pre-block 20),
  584 (pre-block 30). The injected vectors have norm about 1.5, so they were 40-400x too small.
- At layer 30 the replacement is irrelevant: a zero vector, two different anchors, 100x an
  anchor, and the original `X` residual all give the identical output ("The word "X" is a
  letter..."). By layer 30 the answer is already carried by other positions that attended
  to `X` in blocks 0-29.
- Additive injection `h_L[X] + s*V` does not fix this at layer 30: even with
  `||s*V||` = 3x the residual norm, all vectors still give "X".
  Layers 10 and 20 only start to respond at about 3x.

Full additive run (`configs/trajectory_layer{10,20,30}_add.yaml`, `SUFFIX=_add
scripts/run_layer_trajectories.sh`), `s` set so that the median anchor has norm 3x the
residual norm at that layer (s = 115, 228, 1207). CSVs: `manual_review_positions_WORDS_LAYER{10,20,30}_ADD.csv`.

| | Layer 10 | Layer 20 | Layer 30 |
|---|---:|---:|---:|
| quoted word is `X`/`x`/`AX`... | 98% | 62% | 100% |
| `small → large` | 0.018 | 0.148 | 0.005 |
| `cold → hot` | -0.001 | 0.087 | 0.007 |
| random | 0.018 | 0.145 | 0.001 |
| inter-direction baseline | -0.008 | 0.105 | -0.003 |

No direction-specific signal. The layer-20 numbers are high because outputs fall into a few
modes (`X`, `what`, `meaning`) that are shared across anchors; the random control
(0.145) equals `small → large` (0.148), so this is not direction consistency.

Practical consequence: with the placeholder in the middle of a chat prompt, single-position
injection at depth cannot steer the answer, whether replacing or adding. Fixing it needs a
different prompt design (for example a Patchscopes-style prompt where the patched token is
the last position, so nothing downstream has already read `X`).

## Next steps

1. Repeat with `match_target_norm` scaling of anchors and directions at each layer.
2. Build directions from residual states at the same layer (for example
   `h_L("large") - h_L("small")`) instead of embedding differences.
3. Use more layers (a sweep) and a few more lexical pairs for tighter CIs.
