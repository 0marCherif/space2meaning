from __future__ import annotations

import numpy as np

from space_to_meaning.analysis import (
    _between_group_similarities,
    _extract_transformation,
    _trajectory_metrics,
    _within_group_similarities,
)


def test_within_similarity_exceeds_between_for_separated_groups() -> None:
    embeddings = np.asarray(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [0.0, 1.0],
            [0.01, 0.99],
        ]
    )
    labels = ["a", "a", "b", "b"]
    within = _within_group_similarities(embeddings, labels)
    between = _between_group_similarities(embeddings, labels, seed=0)
    assert np.mean(within) > np.mean(between)


def test_parallel_semantic_deltas_are_detected() -> None:
    rows = []
    embeddings = []
    for anchor, base in (("a", np.array([1.0, 0.0])), ("b", np.array([0.8, 0.2]))):
        for alpha in (0.0, 1.0, 2.0):
            rows.append(
                {
                    "anchor_id": anchor,
                    "direction_id": "d0",
                    "alpha": alpha,
                    "text": "A sufficiently long valid synthetic description.",
                }
            )
            vector = base + alpha * np.array([0.0, 0.2])
            embeddings.append(vector / np.linalg.norm(vector))
    records, frame = _trajectory_metrics(rows, np.asarray(embeddings))
    assert not frame.empty
    assert any(record["category"] == "intra-direction" for record in records)


def test_markdown_transformation_is_extracted() -> None:
    text = "Analysis\n\n**Transformation**: A shift toward warmth.\n"
    assert _extract_transformation(text) == "A shift toward warmth."
