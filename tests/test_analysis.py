from __future__ import annotations

import numpy as np

from space_to_meaning.analysis import (
    _between_group_similarities,
    _extract_transformation,
    _layer_patchscope_metrics,
    _layer_point_metrics,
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


def test_layer_metrics_preserve_token_identity_across_layers() -> None:
    rows = []
    embeddings = []
    token_vectors = {"small": np.array([1.0, 0.0]), "large": np.array([0.0, 1.0])}
    for token, vector in token_vectors.items():
        for order, boundary in enumerate(("embedding", "pre_block_0")):
            for repetition in range(2):
                rows.append(
                    {
                        "token": token,
                        "condition": "raw_embedding",
                        "scale_mode": "raw",
                        "boundary": boundary,
                        "boundary_order": order,
                        "repetition": repetition,
                        "text": "A sufficiently long valid synthetic token definition.",
                    }
                )
                embeddings.append(vector + np.array([0.001 * repetition, 0.0]))
    config = {
        "experiment": {"seed": 4},
        "analysis": {"bootstrap_samples": 20},
    }
    records, pairwise = _layer_patchscope_metrics(
        rows, np.asarray(embeddings), config
    )
    assert not pairwise.empty
    retrieval = [
        record
        for record in records
        if record["metric"] == "layer_definition_retrieval_accuracy"
    ]
    gaps = [
        record
        for record in records
        if record["metric"] == "layer_definition_cosine_gap"
    ]
    assert retrieval[0]["mean"] == 1.0
    assert gaps[0]["mean"] > 0.9


def test_layer_point_metrics_use_point_baselines() -> None:
    rows = []
    embeddings = []
    for point_id, vector in (
        ("p0", np.array([1.0, 0.0])),
        ("p1", np.array([0.0, 1.0])),
    ):
        for order, boundary in enumerate(("embedding", "pre_block_0")):
            rows.append(
                {
                    "point_id": point_id,
                    "boundary": boundary,
                    "boundary_order": order,
                    "text": "A sufficiently long valid synthetic point definition.",
                }
            )
            embeddings.append(vector)
    config = {
        "experiment": {"seed": 4},
        "analysis": {"bootstrap_samples": 20},
    }
    records, pairwise = _layer_point_metrics(rows, np.asarray(embeddings), config)
    assert "point_id" in pairwise.columns
    assert any(record["category"] == "intra_point" for record in records)
    assert any(
        record["metric"] == "layer_definition_retrieval_accuracy"
        and record["mean"] == 1.0
        for record in records
    )
