# Space-to-Meaning

This project tests whether an instruction-tuned language model can produce
reproducible natural-language descriptions of continuous points in its input
embedding space, and whether parallel trajectories reveal a shared semantic
interpretation of a direction.

The intervention replaces one placeholder token's vector immediately after the
input embedding lookup. Model weights remain frozen.

## Setup

```bash
uv sync --extra dev
uv run space-to-meaning inspect --config configs/smoke.yaml
uv run space-to-meaning all --config configs/smoke.yaml
```

The executable default is the public `Qwen/Qwen3-8B`, with thinking disabled
for concise descriptions. Gemma 3 12B IT is an architecturally suitable
alternative when authenticated access to its gated weights is available.

Gemma 4 is deliberately not the primary subject: its Per-Layer Embeddings
reintroduce discrete token identity at every layer, so changing only the initial
lookup embedding does not define a clean single-space intervention.

## Commands

- `inspect`: inspect tokenization and embedding geometry.
- `stability`: generate repeated descriptions for fixed continuous points.
- `trajectories`: generate descriptions along parallel trajectories.
- `layer-patchscope`: compare definitions produced by token interventions at
  explicit residual-stream depths.
- `layer-points`: sweep sampled continuous points across residual-stream depths.
- `analyze`: compute semantic stability and trajectory metrics.
- `report`: ask the subject model to describe each trajectory.
- `all`: run the complete pipeline in dependency order.

Every run is written to `runs/<run_id>/`. The resolved configuration, random
seeds, model metadata, tensors, generations and metrics are stored together.

## Scientific scope

The vector-to-text mechanism is closely related to SelfIE and Patchscopes. The
specific research question here is whether a direction can be characterized
from repeated textual changes across multiple parallel trajectories. See
[`docs/literature_review.md`](docs/literature_review.md) and
[`docs/methodology.md`](docs/methodology.md).

## Results and paper

The Qwen3-8B pilot found that valid descriptions of the same continuous point
are substantially more similar than descriptions of different points (mean
cosine 0.808 versus 0.525). Two individual lexical directions produced
cross-anchor semantic-delta gaps of 0.100 and 0.156, while their arithmetic
mean and a norm-matched random direction did not.

- [`reports/mvp_results.md`](reports/mvp_results.md) gives the complete
  experiment-level interpretation.
- [`paper/main.tex`](paper/main.tex) is an anonymous ACL-format paper draft.
- [`runs/README.md`](runs/README.md) documents the two curated, fully tracked
  runs used by the paper.

The curated run data is about 9.2 MB in total and contains no file larger than
2.4 MB, so it can be committed directly to GitHub without Git LFS. Other runs
remain ignored by default.
