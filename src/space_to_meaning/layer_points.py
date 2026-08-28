from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .io import append_jsonl, read_jsonl
from .layer_patchscope import _layer_indices
from .model import InjectedLanguageModel


def run_layer_points(
    subject: InjectedLanguageModel,
    config: dict[str, Any],
    run_dir: Path,
) -> int:
    section = config.get("layer_points")
    if not section:
        return 0

    bundle = torch.load(run_dir / "points.pt", map_location="cpu", weights_only=False)
    vectors: torch.Tensor = bundle["vectors"]
    metadata: list[dict[str, Any]] = bundle["metadata"]
    kinds = set(section.get("point_kinds", ["random_sphere", "random_gaussian_diag"]))
    selected = [
        (vector, point)
        for vector, point in zip(vectors, metadata, strict=True)
        if point["kind"] in kinds
    ]
    maximum = section.get("max_points")
    if maximum is not None:
        selected = selected[: int(maximum)]
    if not selected:
        raise ValueError("layer_points selected no points from points.pt.")

    layers = _layer_indices(section.get("layers", "all"), len(subject.decoder_layers))
    boundaries: list[tuple[str, int | None]] = []
    if bool(section.get("include_embedding", True)):
        boundaries.append(("embedding", None))
    boundaries.extend((f"pre_block_{index}", index) for index in layers)
    repetitions = int(section.get("generations_per_cell", 1))
    if repetitions < 1:
        raise ValueError("layer_points.generations_per_cell must be positive.")

    output_path = run_dir / "layer_point_generations.jsonl"
    completed: set[tuple[str, str, int]] = set()
    if output_path.exists():
        completed = {
            (row["point_id"], row["boundary"], int(row["seed"]))
            for row in read_jsonl(output_path)
        }

    base_seed = int(config["experiment"]["seed"]) + 3_000_000
    generated = 0
    for point_index, (vector, point_meta) in enumerate(selected):
        for boundary_index, (boundary, layer_index) in enumerate(boundaries):
            for repetition in range(repetitions):
                seed = (
                    base_seed
                    + point_index * 10_000
                    + boundary_index * 100
                    + repetition
                )
                key = (point_meta["point_id"], boundary, seed)
                if key in completed:
                    continue
                overrides = {
                    "temperature": float(section.get("temperature", 0.0)),
                    "max_new_tokens": int(
                        section.get(
                            "max_new_tokens",
                            subject.config.get("max_new_tokens", 120),
                        )
                    ),
                }
                if layer_index is None:
                    text = subject.describe(vector, seed, **overrides)
                else:
                    text = subject.describe_at_layer(
                        vector,
                        layer_index,
                        seed,
                        **overrides,
                    )
                append_jsonl(
                    output_path,
                    {
                        "experiment": "layer_points",
                        **point_meta,
                        "boundary": boundary,
                        "layer_index": layer_index,
                        "boundary_order": boundary_index,
                        "condition": "raw_vector",
                        "scale_mode": "raw",
                        "injected_norm": float(
                            torch.linalg.vector_norm(vector).item()
                        ),
                        "repetition": repetition,
                        "seed": seed,
                        "text": text,
                    },
                )
                generated += 1
    return generated
