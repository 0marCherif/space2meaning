from __future__ import annotations

import torch

from space_to_meaning.sampling import (
    compute_geometry,
    sample_directions,
    sample_points,
)


class FakeTokenizer:
    def decode(self, token_ids: list[int]) -> str:
        return f"token-{token_ids[0]}"


class FakeSubject:
    def __init__(self) -> None:
        generator = torch.Generator().manual_seed(12)
        self.embedding_weight = torch.randn(100, 16, generator=generator)
        self.tokenizer = FakeTokenizer()
        self.ids = {"small": 1, "large": 2, "cold": 3, "hot": 4}

    def token_id(self, text: str) -> int:
        return self.ids[text]


def test_geometry_and_sampling_are_reproducible() -> None:
    subject = FakeSubject()
    geometry = compute_geometry(subject.embedding_weight, sample_size=50)
    config = {
        "point_counts": {
            "random_sphere": 2,
            "random_gaussian_diag": 2,
            "interpolation": 1,
            "extrapolation": 1,
            "token": 1,
        },
        "lexical_pairs": [["small", "large"], ["cold", "hot"]],
        "random_directions": 1,
    }
    points_a, metadata_a = sample_points(subject, config, geometry, seed=42)
    points_b, metadata_b = sample_points(subject, config, geometry, seed=42)
    assert points_a.shape == (7, 16)
    assert torch.equal(points_a, points_b)
    assert metadata_a == metadata_b

    directions, direction_metadata = sample_directions(
        subject, config, seed=43
    )
    assert directions.shape == (4, 16)
    assert [row["kind"] for row in direction_metadata] == [
        "lexical_single",
        "lexical_single",
        "lexical_mean",
        "random_unit",
    ]
