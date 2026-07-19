# Curated experiment data

The repository tracks the two runs used in the paper:

- `20260719T120956Z_pilot/`: 192 point-stability descriptions, 600
  trajectory descriptions, 44 natural-language reports, semantic embeddings,
  pairwise metrics, figures, injected points, and directions.
- `20260719T130852Z_scale_probe/`: 90 descriptions testing input-vector
  multipliers 0.5, 1.0, and 2.0.

Every directory is self-contained:

- `config.yaml` and `metadata.json` record parameters, software, hardware, and
  model/tokenizer details.
- `*_generations.jsonl` and `reports.jsonl` are the primary generated data.
- `points.pt`, `directions.pt`, and `geometry.pt` store the actual intervention
  vectors and embedding statistics.
- `*_embeddings.npy` and pairwise CSV files are derived analysis artifacts.
- `metrics.csv` and `analysis_summary.json` contain aggregate results.

The complete curated data is approximately 9.2 MB. No file approaches GitHub's
100 MB per-file limit, so Git LFS is not required for these runs. Future,
larger runs should be published as release assets or in a dedicated dataset
repository rather than accumulated in Git history.
