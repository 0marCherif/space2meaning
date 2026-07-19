from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .io import append_jsonl, read_jsonl
from .model import InjectedLanguageModel


def run_trajectories(
    subject: InjectedLanguageModel,
    config: dict[str, Any],
    run_dir: Path,
) -> int:
    point_bundle = torch.load(
        run_dir / "points.pt", map_location="cpu", weights_only=False
    )
    direction_bundle = torch.load(
        run_dir / "directions.pt", map_location="cpu", weights_only=False
    )
    points: torch.Tensor = point_bundle["vectors"]
    point_metadata: list[dict[str, Any]] = point_bundle["metadata"]
    directions: torch.Tensor = direction_bundle["vectors"]
    direction_metadata: list[dict[str, Any]] = direction_bundle["metadata"]

    preferred = [
        index
        for index, metadata in enumerate(point_metadata)
        if metadata["kind"] != "token"
    ]
    fallback = [
        index
        for index, metadata in enumerate(point_metadata)
        if metadata["kind"] == "token"
    ]
    anchor_indices = (preferred + fallback)[: int(config["trajectories"]["anchors"])]
    if len(anchor_indices) < int(config["trajectories"]["anchors"]):
        raise ValueError("Not enough sampled points to satisfy the requested anchor count.")

    output_path = run_dir / "trajectory_generations.jsonl"
    completed: set[tuple[str, str, float, int]] = set()
    if output_path.exists():
        completed = {
            (
                row["anchor_id"],
                row["direction_id"],
                float(row["alpha"]),
                int(row["seed"]),
            )
            for row in read_jsonl(output_path)
        }

    alphas = [float(alpha) for alpha in config["sampling"]["alphas"]]
    repetitions = int(config["trajectories"]["generations_per_position"])
    base_seed = int(config["experiment"]["seed"]) + 1_000_000
    generated = 0
    for anchor_order, point_index in enumerate(anchor_indices):
        anchor = points[point_index]
        anchor_meta = point_metadata[point_index]
        for direction_index, (direction, direction_meta) in enumerate(
            zip(directions, direction_metadata, strict=True)
        ):
            for alpha_index, alpha in enumerate(alphas):
                vector = anchor + alpha * direction
                for repetition in range(repetitions):
                    seed = (
                        base_seed
                        + anchor_order * 100_000
                        + direction_index * 10_000
                        + alpha_index * 100
                        + repetition
                    )
                    key = (
                        anchor_meta["point_id"],
                        direction_meta["direction_id"],
                        alpha,
                        seed,
                    )
                    if key in completed:
                        continue
                    text = subject.describe(vector, seed)
                    append_jsonl(
                        output_path,
                        {
                            "experiment": "trajectory",
                            "anchor_id": anchor_meta["point_id"],
                            "anchor_kind": anchor_meta["kind"],
                            **direction_meta,
                            "alpha": alpha,
                            "vector_norm": float(
                                torch.linalg.vector_norm(vector).item()
                            ),
                            "seed": seed,
                            "text": text,
                        },
                    )
                    generated += 1
    return generated
