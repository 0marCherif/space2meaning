from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .io import append_jsonl, read_jsonl
from .model import InjectedLanguageModel


def run_stability(
    subject: InjectedLanguageModel,
    config: dict[str, Any],
    run_dir: Path,
) -> int:
    bundle = torch.load(run_dir / "points.pt", map_location="cpu", weights_only=False)
    vectors: torch.Tensor = bundle["vectors"]
    metadata: list[dict[str, Any]] = bundle["metadata"]
    output_path = run_dir / "stability_generations.jsonl"
    completed: set[tuple[str, float, int]] = set()
    if output_path.exists():
        completed = {
            (row["point_id"], float(row["norm_multiplier"]), int(row["seed"]))
            for row in read_jsonl(output_path)
        }

    base_seed = int(config["experiment"]["seed"]) + 10_000
    repetitions = int(config["stability"]["generations_per_point"])
    multipliers = [
        float(value) for value in config["sampling"].get("norm_multipliers", [1.0])
    ]
    generated = 0
    for point_index, (vector, point_meta) in enumerate(zip(vectors, metadata, strict=True)):
        for multiplier_index, multiplier in enumerate(multipliers):
            injected = vector * multiplier
            for repetition in range(repetitions):
                seed = (
                    base_seed
                    + point_index * 10_000
                    + multiplier_index * 1_000
                    + repetition
                )
                key = (point_meta["point_id"], multiplier, seed)
                if key in completed:
                    continue
                text = subject.describe(injected, seed)
                append_jsonl(
                    output_path,
                    {
                        "experiment": "stability",
                        **point_meta,
                        "norm_multiplier": multiplier,
                        "injected_norm": float(torch.linalg.vector_norm(injected).item()),
                        "seed": seed,
                        "text": text,
                    },
                )
                generated += 1
    return generated
