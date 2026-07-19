from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .model import InjectedLanguageModel


@dataclass
class Geometry:
    mean: torch.Tensor
    std: torch.Tensor
    radius_quantiles: torch.Tensor
    median_embedding_norm: float


def compute_geometry(weight: torch.Tensor, sample_size: int = 50_000) -> Geometry:
    vocabulary_size, dimension = weight.shape
    total = torch.zeros(dimension, device=weight.device, dtype=torch.float64)
    total_sq = torch.zeros_like(total)
    chunk_size = 8192
    for start in range(0, vocabulary_size, chunk_size):
        chunk = weight[start : start + chunk_size].to(torch.float64)
        total += chunk.sum(dim=0)
        total_sq += chunk.square().sum(dim=0)
    mean = total / vocabulary_size
    variance = (total_sq / vocabulary_size - mean.square()).clamp_min(1e-12)

    generator = torch.Generator(device="cpu").manual_seed(0)
    ids = torch.randperm(vocabulary_size, generator=generator)[:sample_size]
    sample = weight[ids.to(weight.device)].to(torch.float32)
    mean_float = mean.to(torch.float32)
    radii = torch.linalg.vector_norm(sample - mean_float, dim=1)
    norms = torch.linalg.vector_norm(sample, dim=1)
    quantiles = torch.quantile(
        radii,
        torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], device=radii.device),
    )
    return Geometry(
        mean=mean_float.cpu(),
        std=variance.sqrt().to(torch.float32).cpu(),
        radius_quantiles=quantiles.cpu(),
        median_embedding_norm=float(norms.median().item()),
    )


def _random_token_ids(
    vocabulary_size: int,
    count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    return torch.randint(0, vocabulary_size, (count,), generator=generator)


def sample_points(
    subject: InjectedLanguageModel,
    config: dict[str, Any],
    geometry: Geometry,
    seed: int,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    counts = config["point_counts"]
    weight = subject.embedding_weight
    vocabulary_size, dimension = weight.shape
    vectors: list[torch.Tensor] = []
    metadata: list[dict[str, Any]] = []

    def add(vector: torch.Tensor, kind: str, **details: Any) -> None:
        index = len(vectors)
        vectors.append(vector.detach().to(device="cpu", dtype=torch.float32))
        metadata.append({"point_id": f"p{index:04d}", "kind": kind, **details})

    median_radius = float(geometry.radius_quantiles[2].item())
    for _ in range(int(counts.get("random_sphere", 0))):
        direction = torch.randn(dimension, generator=generator)
        direction /= torch.linalg.vector_norm(direction)
        add(geometry.mean + median_radius * direction, "random_sphere")

    for _ in range(int(counts.get("random_gaussian_diag", 0))):
        point = geometry.mean + geometry.std * torch.randn(
            dimension, generator=generator
        )
        add(point, "random_gaussian_diag")

    for _ in range(int(counts.get("interpolation", 0))):
        ids = _random_token_ids(vocabulary_size, 2, generator)
        lam = float(torch.empty(1).uniform_(0.2, 0.8, generator=generator).item())
        pair = weight[ids.to(weight.device)].to(torch.float32).cpu()
        add(
            (1.0 - lam) * pair[0] + lam * pair[1],
            "interpolation",
            token_ids=ids.tolist(),
            lambda_value=lam,
        )

    for _ in range(int(counts.get("extrapolation", 0))):
        ids = _random_token_ids(vocabulary_size, 2, generator)
        magnitude = float(
            torch.empty(1).uniform_(0.2, 0.6, generator=generator).item()
        )
        lam = -magnitude if len(vectors) % 2 == 0 else 1.0 + magnitude
        pair = weight[ids.to(weight.device)].to(torch.float32).cpu()
        add(
            (1.0 - lam) * pair[0] + lam * pair[1],
            "extrapolation",
            token_ids=ids.tolist(),
            lambda_value=lam,
        )

    lexical_words = [
        word
        for pair in config.get("lexical_pairs", [])
        for word in pair
    ]
    token_ids: list[int] = []
    for word in lexical_words:
        try:
            token_id = subject.token_id(word)
        except ValueError:
            continue
        if token_id not in token_ids:
            token_ids.append(token_id)
    required = int(counts.get("token", 0))
    if len(token_ids) < required:
        token_ids.extend(
            _random_token_ids(
                vocabulary_size, required - len(token_ids), generator
            ).tolist()
        )
    for token_id in token_ids[:required]:
        add(
            weight[token_id].to(torch.float32).cpu(),
            "token",
            token_id=token_id,
            token=subject.tokenizer.decode([token_id]),
        )

    if not vectors:
        raise ValueError("The configuration requested zero points.")
    return torch.stack(vectors), metadata


def sample_directions(
    subject: InjectedLanguageModel,
    config: dict[str, Any],
    seed: int,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weight = subject.embedding_weight
    dimension = weight.shape[1]
    directions: list[torch.Tensor] = []
    metadata: list[dict[str, Any]] = []
    lexical_offsets: list[torch.Tensor] = []

    def add(vector: torch.Tensor, kind: str, **details: Any) -> None:
        vector = vector.to(device="cpu", dtype=torch.float32)
        norm = float(torch.linalg.vector_norm(vector).item())
        if norm == 0:
            return
        index = len(directions)
        directions.append(vector)
        metadata.append(
            {
                "direction_id": f"d{index:03d}",
                "kind": kind,
                "norm": norm,
                **details,
            }
        )

    for source, target in config.get("lexical_pairs", []):
        try:
            source_id = subject.token_id(source)
            target_id = subject.token_id(target)
        except ValueError:
            continue
        offset = (
            weight[target_id].to(torch.float32)
            - weight[source_id].to(torch.float32)
        ).cpu()
        lexical_offsets.append(offset)
        add(
            offset,
            "lexical_single",
            source=source,
            target=target,
            source_id=source_id,
            target_id=target_id,
        )

    if len(lexical_offsets) > 1:
        add(
            torch.stack(lexical_offsets).mean(dim=0),
            "lexical_mean",
            pairs=config.get("lexical_pairs", []),
        )

    if lexical_offsets:
        random_norm = float(
            torch.tensor(
                [torch.linalg.vector_norm(offset) for offset in lexical_offsets]
            )
            .median()
            .item()
        )
    else:
        random_norm = 1.0
    for random_index in range(int(config.get("random_directions", 0))):
        vector = torch.randn(dimension, generator=generator)
        vector = vector / torch.linalg.vector_norm(vector) * random_norm
        add(vector, "random_unit", random_index=random_index)

    if not directions:
        raise ValueError(
            "No valid direction was constructed. Use single-token lexical pairs "
            "or request random directions."
        )
    return torch.stack(directions), metadata


def prepare_vectors(
    subject: InjectedLanguageModel,
    config: dict[str, Any],
    run_dir: Path,
) -> dict[str, Any]:
    geometry = compute_geometry(subject.embedding_weight)
    points, point_metadata = sample_points(
        subject,
        config["sampling"],
        geometry,
        config["experiment"]["seed"],
    )
    directions, direction_metadata = sample_directions(
        subject,
        config["sampling"],
        config["experiment"]["seed"] + 1,
    )
    torch.save(
        {
            "mean": geometry.mean,
            "std": geometry.std,
            "radius_quantiles": geometry.radius_quantiles,
            "median_embedding_norm": geometry.median_embedding_norm,
        },
        run_dir / "geometry.pt",
    )
    torch.save(
        {"vectors": points, "metadata": point_metadata},
        run_dir / "points.pt",
    )
    torch.save(
        {"vectors": directions, "metadata": direction_metadata},
        run_dir / "directions.pt",
    )
    return {
        "point_count": len(point_metadata),
        "direction_count": len(direction_metadata),
        "radius_quantiles": geometry.radius_quantiles.tolist(),
        "median_embedding_norm": geometry.median_embedding_norm,
    }
