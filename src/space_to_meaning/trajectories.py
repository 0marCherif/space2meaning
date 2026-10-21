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

    layer_index_setting = config["trajectories"].get("layer_index")
    layer_index = None if layer_index_setting is None else int(layer_index_setting)
    if layer_index is not None and not 0 <= layer_index < len(subject.decoder_layers):
        raise ValueError(
            f"trajectories.layer_index {layer_index} is outside "
            f"[0, {len(subject.decoder_layers) - 1}]."
        )
    boundary = "embedding" if layer_index is None else f"pre_block_{layer_index}"

    alphas = [float(alpha) for alpha in config["sampling"]["alphas"]]
    repetitions = int(config["trajectories"]["generations_per_position"])
    base_seed = int(config["experiment"]["seed"]) + 1_000_000
    batch_size = int(config["trajectories"].get("batch_size", 1))
    if batch_size < 1:
        raise ValueError("trajectories.batch_size must be positive.")
    injection_mode = str(config["trajectories"].get("injection_mode", "replace"))
    if injection_mode not in {"replace", "add"}:
        raise ValueError("trajectories.injection_mode must be 'replace' or 'add'.")
    if injection_mode == "add" and (layer_index is None or batch_size == 1):
        raise ValueError("injection_mode 'add' needs layer_index and batch_size > 1.")
    # Optional constant rescaling of every injected vector. The multiple is relative
    # to the placeholder's own residual-stream norm at the injection layer, so points
    # and directions keep their relative geometry (one scale per layer, not per vector).
    vector_scale = 1.0
    multiple = config["trajectories"].get("residual_norm_multiple")
    if multiple is not None:
        if layer_index is None:
            raise ValueError("residual_norm_multiple requires layer_index.")
        states = subject.capture_token_states(
            subject.config["prompt"], subject.config.get("placeholder_text", "X")
        )
        residual_norm = float(torch.linalg.vector_norm(states[boundary]).item())
        anchor_norms = torch.linalg.vector_norm(points[anchor_indices], dim=1)
        vector_scale = float(multiple) * residual_norm / float(anchor_norms.median())
    generated = 0
    for anchor_order, point_index in enumerate(anchor_indices):
        anchor = points[point_index]
        anchor_meta = point_metadata[point_index]
        pending: list[dict[str, Any]] = []
        for direction_index, (direction, direction_meta) in enumerate(
            zip(directions, direction_metadata, strict=True)
        ):
            for alpha_index, alpha in enumerate(alphas):
                vector = (anchor + alpha * direction) * vector_scale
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
                    pending.append(
                        {
                            "experiment": "trajectory",
                            "anchor_id": anchor_meta["point_id"],
                            "anchor_kind": anchor_meta["kind"],
                            **direction_meta,
                            "alpha": alpha,
                            "boundary": boundary,
                            "injection_mode": injection_mode,
                            "vector_scale": vector_scale,
                            "layer_index": layer_index,
                            "vector_norm": float(
                                torch.linalg.vector_norm(vector).item()
                            ),
                            "seed": seed,
                            "_vector": vector,
                        }
                    )
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            if batch_size == 1:
                vector = chunk[0]["_vector"]
                seed = chunk[0]["seed"]
                texts = [
                    subject.describe(vector, seed)
                    if layer_index is None
                    else subject.describe_at_layer(vector, layer_index, seed)
                ]
                batch_seed = None
            else:
                batch_seed = base_seed + anchor_order * 100_000 + start // batch_size
                texts = subject.describe_batch(
                    torch.stack([item["_vector"] for item in chunk]),
                    batch_seed,
                    layer_index=layer_index,
                    mode=injection_mode,
                )
            for item, text in zip(chunk, texts, strict=True):
                record = {k: v for k, v in item.items() if k != "_vector"}
                if batch_seed is not None:
                    record["batch_seed"] = batch_seed
                    record["batch_size"] = len(chunk)
                append_jsonl(output_path, {**record, "text": text})
                generated += 1
    return generated
