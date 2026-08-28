from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Hashable
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize

from .io import read_jsonl, save_json


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator == 0:
        return float("nan")
    return float(np.dot(a, b) / denominator)


def _is_malformed(row: dict[str, Any]) -> bool:
    text = row["text"]
    return (
        len(text.strip()) < 30
        or "</think>" in text
        or "<tool_call>" in text
    )


def _within_group_similarities(
    embeddings: np.ndarray,
    labels: list[Hashable],
) -> list[float]:
    groups: dict[Hashable, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)
    values: list[float] = []
    for indices in groups.values():
        values.extend(
            _cosine(embeddings[left], embeddings[right])
            for left, right in combinations(indices, 2)
        )
    return [value for value in values if np.isfinite(value)]


def _between_group_similarities(
    embeddings: np.ndarray,
    labels: list[Hashable],
    seed: int,
    maximum: int = 50_000,
) -> list[float]:
    candidates = [
        (left, right)
        for left, right in combinations(range(len(labels)), 2)
        if labels[left] != labels[right]
    ]
    generator = np.random.default_rng(seed)
    if len(candidates) > maximum:
        selected = generator.choice(len(candidates), size=maximum, replace=False)
        candidates = [candidates[index] for index in selected]
    return [_cosine(embeddings[left], embeddings[right]) for left, right in candidates]


def _bootstrap_ci(
    values: list[float],
    samples: int,
    seed: int,
) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    array = np.asarray(values)
    generator = np.random.default_rng(seed)
    means = np.empty(samples)
    for index in range(samples):
        means[index] = generator.choice(array, size=len(array), replace=True).mean()
    return tuple(np.quantile(means, [0.025, 0.975]).tolist())


def _encode(
    encoder: SentenceTransformer,
    rows: list[dict[str, Any]],
) -> np.ndarray:
    return np.asarray(
        encoder.encode(
            [row["text"] for row in rows],
            batch_size=16,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
    )


def _stability_metrics(
    rows: list[dict[str, Any]],
    embeddings: np.ndarray,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    seed = int(config["experiment"]["seed"])
    bootstrap = int(config["analysis"].get("bootstrap_samples", 2000))
    records: list[dict[str, Any]] = []
    distribution_rows: list[dict[str, Any]] = []
    scopes: dict[str, list[int]] = {
        "all": list(range(len(rows))),
        "continuous_only": [
            index for index, row in enumerate(rows) if row["kind"] != "token"
        ],
        "valid_all": [
            index for index, row in enumerate(rows) if not _is_malformed(row)
        ],
        "valid_continuous_only": [
            index
            for index, row in enumerate(rows)
            if row["kind"] != "token" and not _is_malformed(row)
        ],
    }
    for kind in sorted({row["kind"] for row in rows}):
        scopes[f"kind:{kind}"] = [
            index for index, row in enumerate(rows) if row["kind"] == kind
        ]
    for multiplier in sorted({float(row["norm_multiplier"]) for row in rows}):
        scopes[f"scale:{multiplier:g}"] = [
            index
            for index, row in enumerate(rows)
            if float(row["norm_multiplier"]) == multiplier
        ]

    for scope, indices in scopes.items():
        scoped_embeddings = embeddings[indices]
        labels = [
            (
                rows[index]["point_id"],
                float(rows[index]["norm_multiplier"]),
            )
            for index in indices
        ]
        within = _within_group_similarities(scoped_embeddings, labels)
        between = _between_group_similarities(
            scoped_embeddings, labels, seed
        )
        if not within or not between:
            continue
        for category, values in (
            ("intra_point", within),
            ("inter_point", between),
        ):
            low, high = _bootstrap_ci(values, bootstrap, seed)
            records.append(
                {
                    "metric": "description_cosine",
                    "scope": scope,
                    "category": category,
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "ci_low": low,
                    "ci_high": high,
                    "count": len(values),
                }
            )
            distribution_rows.extend(
                {
                    "scope": scope,
                    "category": category.replace("_", "-"),
                    "cosine_similarity": value,
                }
                for value in values
            )
        records.append(
            {
                "metric": "description_cosine_gap",
                "scope": scope,
                "category": "intra_minus_inter",
                "mean": float(np.mean(within) - np.mean(between)),
                "median": float(np.median(within) - np.median(between)),
                "count": min(len(within), len(between)),
            }
        )
    return records, pd.DataFrame(distribution_rows)


def _trajectory_metrics(
    rows: list[dict[str, Any]],
    embeddings: np.ndarray,
    config: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    grouped: dict[tuple[str, str, float], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        if _is_malformed(row):
            continue
        grouped[
            (
                row["anchor_id"],
                row["direction_id"],
                float(row["alpha"]),
            )
        ].append(index)
    means = {
        key: embeddings[indices].mean(axis=0)
        for key, indices in grouped.items()
    }
    means = {key: normalize(value.reshape(1, -1))[0] for key, value in means.items()}

    deltas: list[dict[str, Any]] = []
    anchor_directions = sorted({(key[0], key[1]) for key in means})
    for anchor_id, direction_id in anchor_directions:
        alphas = sorted(
            key[2]
            for key in means
            if key[0] == anchor_id and key[1] == direction_id
        )
        for left, right in zip(alphas, alphas[1:], strict=False):
            deltas.append(
                {
                    "anchor_id": anchor_id,
                    "direction_id": direction_id,
                    "alpha_from": left,
                    "alpha_to": right,
                    "vector": means[(anchor_id, direction_id, right)]
                    - means[(anchor_id, direction_id, left)],
                }
            )

    similarities: list[dict[str, Any]] = []
    for left, right in combinations(deltas, 2):
        same_step = (
            left["alpha_from"] == right["alpha_from"]
            and left["alpha_to"] == right["alpha_to"]
        )
        if not same_step or left["anchor_id"] == right["anchor_id"]:
            continue
        same_direction = left["direction_id"] == right["direction_id"]
        similarities.append(
            {
                "category": "intra-direction" if same_direction else "inter-direction",
                "direction_id": left["direction_id"] if same_direction else "mixed",
                "alpha_from": left["alpha_from"],
                "alpha_to": left["alpha_to"],
                "cosine_similarity": _cosine(left["vector"], right["vector"]),
            }
        )
    frame = pd.DataFrame(similarities).dropna()
    records: list[dict[str, Any]] = []
    if not frame.empty:
        bootstrap = int((config or {}).get("analysis", {}).get("bootstrap_samples", 2000))
        seed = int((config or {}).get("experiment", {}).get("seed", 0))
        baseline = frame.loc[
            frame["category"] == "inter-direction", "cosine_similarity"
        ].tolist()
        for (category, direction_id), group in frame.groupby(
            ["category", "direction_id"]
        ):
            scores = group["cosine_similarity"].tolist()
            low, high = _bootstrap_ci(scores, bootstrap, seed)
            records.append(
                {
                    "metric": "semantic_delta_cosine",
                    "category": category,
                    "direction_id": direction_id,
                    "mean": float(np.mean(scores)),
                    "median": float(np.median(scores)),
                    "ci_low": low,
                    "ci_high": high,
                    "count": int(len(group)),
                }
            )
            if category == "intra-direction" and baseline:
                records.append(
                    {
                        "metric": "semantic_delta_cosine_gap",
                        "category": "intra_minus_inter",
                        "direction_id": direction_id,
                        "mean": float(np.mean(scores) - np.mean(baseline)),
                        "median": float(np.median(scores) - np.median(baseline)),
                        "count": int(len(group)),
                    }
                )
    return records, frame


def _report_metrics(
    rows: list[dict[str, Any]],
    embeddings: np.ndarray,
    metric_name: str,
) -> list[dict[str, Any]]:
    trajectory_indices = [
        index for index, row in enumerate(rows) if row["report_type"] == "trajectory"
    ]
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for left, right in combinations(trajectory_indices, 2):
        same_direction = rows[left]["direction_id"] == rows[right]["direction_id"]
        category = "intra-direction" if same_direction else "inter-direction"
        direction_id = rows[left]["direction_id"] if same_direction else "mixed"
        values[(category, direction_id)].append(
            _cosine(embeddings[left], embeddings[right])
        )
    return [
        {
            "metric": metric_name,
            "category": category,
            "direction_id": direction_id,
            "mean": float(np.mean(scores)),
            "median": float(np.median(scores)),
            "count": len(scores),
        }
        for (category, direction_id), scores in values.items()
    ]


def _extract_transformation(text: str) -> str:
    matches = re.findall(
        r"\*{0,2}(?:Shared\s+)?Transformation\*{0,2}\s*:\s*"
        r"(.+?)(?:\*\*|\n|$)",
        text,
        flags=re.IGNORECASE,
    )
    if not matches:
        return text
    return matches[-1].strip().strip("*").strip()


def _quality_metrics(
    rows: list[dict[str, Any]],
    source: str,
) -> list[dict[str, Any]]:
    lengths = np.asarray([len(row["text"]) for row in rows])
    malformed = np.asarray(
        [_is_malformed(row) for row in rows]
    )
    return [
        {
            "metric": "text_length_characters",
            "category": source,
            "mean": float(lengths.mean()),
            "median": float(np.median(lengths)),
            "count": int(len(lengths)),
        },
        {
            "metric": "malformed_output_rate",
            "category": source,
            "mean": float(malformed.mean()),
            "median": float(np.median(malformed)),
            "count": int(len(malformed)),
        },
    ]


def _layer_patchscope_metrics(
    rows: list[dict[str, Any]],
    embeddings: np.ndarray,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    seed = int(config["experiment"]["seed"])
    bootstrap = int(config["analysis"].get("bootstrap_samples", 2000))
    grouped: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        if not _is_malformed(row):
            grouped[
                (
                    row["token"],
                    row["condition"],
                    row["scale_mode"],
                    row["boundary"],
                )
            ].append(index)
    centroids = {
        key: normalize(embeddings[indices].mean(axis=0).reshape(1, -1))[0]
        for key, indices in grouped.items()
    }
    order = {
        row["boundary"]: int(row["boundary_order"])
        for row in rows
    }
    details: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []

    def add_record(
        metric: str,
        category: str,
        values: list[float],
        **fields: Any,
    ) -> None:
        finite = [value for value in values if np.isfinite(value)]
        if not finite:
            return
        low, high = _bootstrap_ci(finite, bootstrap, seed)
        records.append(
            {
                "metric": metric,
                "category": category,
                **fields,
                "mean": float(np.mean(finite)),
                "median": float(np.median(finite)),
                "ci_low": low,
                "ci_high": high,
                "count": len(finite),
            }
        )

    for key, indices in grouped.items():
        values = _within_group_similarities(
            embeddings[indices],
            [key] * len(indices),
        )
        add_record(
            "layer_within_cell_cosine",
            "repetitions",
            values,
            token=key[0],
            condition=key[1],
            scale_mode=key[2],
            boundary=key[3],
        )

    conditions = sorted({key[1] for key in centroids})
    scales = sorted({key[2] for key in centroids})
    for condition in conditions:
        for scale_mode in scales:
            boundaries = sorted(
                {
                    key[3]
                    for key in centroids
                    if key[1] == condition and key[2] == scale_mode
                },
                key=order.get,
            )
            for left_boundary, right_boundary in combinations(boundaries, 2):
                tokens = sorted(
                    {
                        key[0]
                        for key in centroids
                        if key[1:] == (condition, scale_mode, left_boundary)
                        and (
                            key[0],
                            condition,
                            scale_mode,
                            right_boundary,
                        )
                        in centroids
                    }
                )
                intra: list[float] = []
                inter_by_token: list[float] = []
                for token in tokens:
                    left = centroids[(token, condition, scale_mode, left_boundary)]
                    right = centroids[(token, condition, scale_mode, right_boundary)]
                    value = _cosine(left, right)
                    intra.append(value)
                    details.append(
                        {
                            "metric": "layer_definition_cosine",
                            "category": "intra_token",
                            "token": token,
                            "condition": condition,
                            "scale_mode": scale_mode,
                            "layer_from": left_boundary,
                            "layer_to": right_boundary,
                            "value": value,
                        }
                    )
                    mismatched = [
                        _cosine(
                            left,
                            centroids[
                                (
                                    other,
                                    condition,
                                    scale_mode,
                                    right_boundary,
                                )
                            ],
                        )
                        for other in tokens
                        if other != token
                    ]
                    if mismatched:
                        inter_by_token.append(float(np.mean(mismatched)))
                fields = {
                    "condition": condition,
                    "scale_mode": scale_mode,
                    "layer_from": left_boundary,
                    "layer_to": right_boundary,
                }
                add_record(
                    "layer_definition_cosine",
                    "intra_token",
                    intra,
                    **fields,
                )
                add_record(
                    "layer_definition_cosine",
                    "inter_token",
                    inter_by_token,
                    **fields,
                )
                if intra and inter_by_token:
                    gaps = [
                        left - right
                        for left, right in zip(intra, inter_by_token, strict=True)
                    ]
                    add_record(
                        "layer_definition_cosine_gap",
                        "intra_minus_inter",
                        gaps,
                        **fields,
                    )
                if len(tokens) > 1:
                    correct: list[float] = []
                    reciprocal_ranks: list[float] = []
                    for token in tokens:
                        query = centroids[
                            (token, condition, scale_mode, right_boundary)
                        ]
                        ranked = sorted(
                            tokens,
                            key=lambda candidate: _cosine(
                                query,
                                centroids[
                                    (
                                        candidate,
                                        condition,
                                        scale_mode,
                                        left_boundary,
                                    )
                                ],
                            ),
                            reverse=True,
                        )
                        rank = ranked.index(token) + 1
                        correct.append(float(rank == 1))
                        reciprocal_ranks.append(1.0 / rank)
                    add_record(
                        "layer_definition_retrieval_accuracy",
                        "top_1",
                        correct,
                        chance=1.0 / len(tokens),
                        **fields,
                    )
                    add_record(
                        "layer_definition_retrieval_mrr",
                        "mrr",
                        reciprocal_ranks,
                        **fields,
                    )

    tokens = sorted({key[0] for key in centroids})
    boundaries = sorted({key[3] for key in centroids}, key=order.get)
    for scale_mode in scales:
        for boundary in boundaries:
            values = [
                _cosine(
                    centroids[(token, "raw_embedding", scale_mode, boundary)],
                    centroids[(token, "matched_contextual", scale_mode, boundary)],
                )
                for token in tokens
                if (token, "raw_embedding", scale_mode, boundary) in centroids
                and (token, "matched_contextual", scale_mode, boundary) in centroids
            ]
            add_record(
                "raw_vs_contextual_cosine",
                "condition_comparison",
                values,
                scale_mode=scale_mode,
                boundary=boundary,
            )
    for condition in conditions:
        for boundary in boundaries:
            values = [
                _cosine(
                    centroids[(token, condition, "raw", boundary)],
                    centroids[(token, condition, "match_target_norm", boundary)],
                )
                for token in tokens
                if (token, condition, "raw", boundary) in centroids
                and (token, condition, "match_target_norm", boundary) in centroids
            ]
            add_record(
                "raw_vs_norm_matched_cosine",
                "scale_comparison",
                values,
                condition=condition,
                boundary=boundary,
            )

    for (condition, scale_mode, boundary), indices in _group_indices(
        rows, ("condition", "scale_mode", "boundary")
    ).items():
        scoped = [rows[index] for index in indices]
        for record in _quality_metrics(
            scoped, f"layer_patchscope:{condition}:{scale_mode}:{boundary}"
        ):
            records.append(record)
    return records, pd.DataFrame(details)


def _group_indices(
    rows: list[dict[str, Any]],
    fields: tuple[str, ...],
) -> dict[tuple[Any, ...], list[int]]:
    groups: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[tuple(row[field] for field in fields)].append(index)
    return groups


def _layer_point_metrics(
    rows: list[dict[str, Any]],
    embeddings: np.ndarray,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    seed = int(config["experiment"]["seed"])
    bootstrap = int(config["analysis"].get("bootstrap_samples", 2000))
    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        if not _is_malformed(row):
            grouped[(row["point_id"], row["boundary"])].append(index)
    centroids = {
        key: normalize(embeddings[indices].mean(axis=0).reshape(1, -1))[0]
        for key, indices in grouped.items()
    }
    order = {row["boundary"]: int(row["boundary_order"]) for row in rows}
    boundaries = sorted({key[1] for key in centroids}, key=order.get)
    records: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []

    def add_record(
        metric: str,
        category: str,
        values: np.ndarray,
        **fields: Any,
    ) -> None:
        finite = values[np.isfinite(values)]
        if not finite.size:
            return
        low, high = _bootstrap_ci(finite.tolist(), bootstrap, seed)
        records.append(
            {
                "metric": metric,
                "category": category,
                **fields,
                "mean": float(finite.mean()),
                "median": float(np.median(finite)),
                "ci_low": low,
                "ci_high": high,
                "count": int(finite.size),
            }
        )

    for (point_id, boundary), indices in grouped.items():
        within = np.asarray(
            _within_group_similarities(
                embeddings[indices],
                [(point_id, boundary)] * len(indices),
            )
        )
        add_record(
            "layer_within_cell_cosine",
            "repetitions",
            within,
            point_id=point_id,
            boundary=boundary,
        )

    for left_boundary, right_boundary in combinations(boundaries, 2):
        point_ids = sorted(
            point_id
            for point_id in {key[0] for key in centroids}
            if (point_id, left_boundary) in centroids
            and (point_id, right_boundary) in centroids
        )
        if not point_ids:
            continue
        left = np.stack(
            [centroids[(point_id, left_boundary)] for point_id in point_ids]
        )
        right = np.stack(
            [centroids[(point_id, right_boundary)] for point_id in point_ids]
        )
        similarity = left @ right.T
        intra = np.diag(similarity)
        fields = {
            "layer_from": left_boundary,
            "layer_to": right_boundary,
        }
        add_record(
            "layer_definition_cosine",
            "intra_point",
            intra,
            **fields,
        )
        for point_id, value in zip(point_ids, intra, strict=True):
            details.append(
                {
                    "metric": "layer_definition_cosine",
                    "category": "intra_point",
                    "point_id": point_id,
                    **fields,
                    "value": float(value),
                }
            )
        if len(point_ids) > 1:
            inter = (similarity.sum(axis=1) - intra) / (len(point_ids) - 1)
            add_record(
                "layer_definition_cosine",
                "inter_point",
                inter,
                **fields,
            )
            add_record(
                "layer_definition_cosine_gap",
                "intra_minus_inter",
                intra - inter,
                **fields,
            )
            ranks = 1 + (similarity > intra[:, None]).sum(axis=1)
            add_record(
                "layer_definition_retrieval_accuracy",
                "top_1",
                (ranks == 1).astype(float),
                chance=1.0 / len(point_ids),
                **fields,
            )
            add_record(
                "layer_definition_retrieval_mrr",
                "mrr",
                1.0 / ranks,
                **fields,
            )
    return records, pd.DataFrame(details)


def run_analysis(config: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    encoder = SentenceTransformer(config["analysis"]["encoder"])
    metrics: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"encoder": config["analysis"]["encoder"]}

    stability_path = run_dir / "stability_generations.jsonl"
    if stability_path.exists():
        stability_rows = read_jsonl(stability_path)
        metrics.extend(_quality_metrics(stability_rows, "stability"))
        stability_embeddings = _encode(encoder, stability_rows)
        np.save(run_dir / "stability_embeddings.npy", stability_embeddings)
        records, distribution = _stability_metrics(
            stability_rows, stability_embeddings, config
        )
        metrics.extend(records)
        distribution.to_csv(run_dir / "stability_pairwise.csv", index=False)
        overall_distribution = distribution[distribution["scope"] == "all"]
        plt.figure(figsize=(7, 4))
        sns.violinplot(
            data=overall_distribution,
            x="category",
            y="cosine_similarity",
            inner="quart",
        )
        plt.title("Description similarity within and between points")
        plt.xlabel("Pair category")
        plt.ylabel("Cosine similarity")
        plt.tight_layout()
        plt.savefig(run_dir / "figures" / "stability_intra_inter.png", dpi=180)
        plt.close()

    trajectory_path = run_dir / "trajectory_generations.jsonl"
    if trajectory_path.exists():
        trajectory_rows = read_jsonl(trajectory_path)
        metrics.extend(_quality_metrics(trajectory_rows, "trajectory"))
        trajectory_embeddings = _encode(encoder, trajectory_rows)
        np.save(run_dir / "trajectory_embeddings.npy", trajectory_embeddings)
        records, delta_frame = _trajectory_metrics(
            trajectory_rows, trajectory_embeddings, config
        )
        metrics.extend(records)
        delta_frame.to_csv(run_dir / "trajectory_delta_pairwise.csv", index=False)
        if not delta_frame.empty:
            plt.figure(figsize=(8, 4))
            sns.boxplot(
                data=delta_frame,
                x="category",
                y="cosine_similarity",
            )
            plt.title("Semantic-delta consistency within and between directions")
            plt.xlabel("Pair category")
            plt.ylabel("Cosine similarity")
            plt.tight_layout()
            plt.savefig(
                run_dir / "figures" / "trajectory_delta_consistency.png", dpi=180
            )
            plt.close()

    report_path = run_dir / "reports.jsonl"
    if report_path.exists():
        report_rows = read_jsonl(report_path)
        metrics.extend(_quality_metrics(report_rows, "report"))
        report_embeddings = _encode(encoder, report_rows)
        np.save(run_dir / "report_embeddings.npy", report_embeddings)
        metrics.extend(
            _report_metrics(report_rows, report_embeddings, "report_full_cosine")
        )
        core_rows = [
            {**row, "text": _extract_transformation(row["text"])}
            for row in report_rows
        ]
        pd.DataFrame(core_rows).to_csv(
            run_dir / "report_transformations.csv", index=False
        )
        core_embeddings = _encode(encoder, core_rows)
        np.save(run_dir / "report_transformation_embeddings.npy", core_embeddings)
        metrics.extend(
            _report_metrics(
                core_rows,
                core_embeddings,
                "report_transformation_cosine",
            )
        )

    layer_path = run_dir / "layer_patchscope_generations.jsonl"
    if layer_path.exists():
        layer_rows = read_jsonl(layer_path)
        metrics.extend(_quality_metrics(layer_rows, "layer_patchscope"))
        layer_embeddings = _encode(encoder, layer_rows)
        np.save(run_dir / "layer_patchscope_embeddings.npy", layer_embeddings)
        records, pairwise = _layer_patchscope_metrics(
            layer_rows, layer_embeddings, config
        )
        metrics.extend(records)
        pairwise.to_csv(run_dir / "layer_patchscope_pairwise.csv", index=False)
        primary = [
            record
            for record in records
            if record["metric"] == "layer_definition_cosine"
            and record["category"] == "intra_token"
            and record.get("condition") == "raw_embedding"
            and record.get("scale_mode") == "raw"
        ]
        if primary:
            boundaries = sorted(
                {
                    record["layer_from"]
                    for record in primary
                }
                | {record["layer_to"] for record in primary},
                key=lambda value: (
                    -1
                    if value == "embedding"
                    else int(value.removeprefix("pre_block_"))
                ),
            )
            heatmap = pd.DataFrame(
                np.eye(len(boundaries)),
                index=boundaries,
                columns=boundaries,
            )
            for record in primary:
                heatmap.loc[record["layer_from"], record["layer_to"]] = record["mean"]
                heatmap.loc[record["layer_to"], record["layer_from"]] = record["mean"]
            heatmap.to_csv(run_dir / "layer_patchscope_agreement_matrix.csv")
            plt.figure(figsize=(10, 8))
            sns.heatmap(heatmap, vmin=-1, vmax=1, cmap="vlag")
            plt.title("Raw token-embedding definition agreement across layers")
            plt.xlabel("Patched boundary")
            plt.ylabel("Patched boundary")
            plt.tight_layout()
            plt.savefig(
                run_dir / "figures" / "layer_agreement_heatmap.png",
                dpi=180,
            )
            plt.close()
        retrieval = pd.DataFrame(
            [
                record
                for record in records
                if record["metric"] == "layer_definition_retrieval_accuracy"
                and record.get("condition") == "raw_embedding"
                and record.get("scale_mode") == "raw"
                and record.get("layer_from") == "embedding"
            ]
        )
        if not retrieval.empty:
            retrieval = retrieval.sort_values(
                "layer_to",
                key=lambda values: values.map(
                    lambda value: int(value.removeprefix("pre_block_"))
                ),
            )
            plt.figure(figsize=(9, 4))
            sns.lineplot(data=retrieval, x="layer_to", y="mean", marker="o")
            plt.axhline(
                float(retrieval["chance"].iloc[0]),
                color="black",
                linestyle="--",
                label="chance",
            )
            plt.xticks(rotation=60, ha="right")
            plt.title("Token retrieval from embedding to patched layer")
            plt.xlabel("Target boundary")
            plt.ylabel("Top-1 retrieval accuracy")
            plt.legend()
            plt.tight_layout()
            plt.savefig(
                run_dir / "figures" / "layer_retrieval_accuracy.png",
                dpi=180,
            )
            plt.close()

    layer_point_path = run_dir / "layer_point_generations.jsonl"
    if layer_point_path.exists():
        point_rows = read_jsonl(layer_point_path)
        metrics.extend(_quality_metrics(point_rows, "layer_points"))
        point_embeddings = _encode(encoder, point_rows)
        np.save(run_dir / "layer_point_embeddings.npy", point_embeddings)
        records, pairwise = _layer_point_metrics(
            point_rows, point_embeddings, config
        )
        for record in records:
            record["scope"] = "all"
        family_records: list[dict[str, Any]] = []
        for kind in sorted({row["kind"] for row in point_rows}):
            indices = [
                index
                for index, row in enumerate(point_rows)
                if row["kind"] == kind
            ]
            scoped_records, _ = _layer_point_metrics(
                [point_rows[index] for index in indices],
                point_embeddings[indices],
                config,
            )
            for record in scoped_records:
                record["scope"] = f"kind:{kind}"
            family_records.extend(scoped_records)
        records.extend(family_records)
        metrics.extend(records)
        pairwise.to_csv(run_dir / "layer_point_pairwise.csv", index=False)
        primary = [
            record
            for record in records
            if record["metric"] == "layer_definition_cosine"
            and record["category"] == "intra_point"
            and record["scope"] == "all"
        ]
        if primary:
            boundaries = sorted(
                {
                    record["layer_from"]
                    for record in primary
                }
                | {record["layer_to"] for record in primary},
                key=lambda value: (
                    -1
                    if value == "embedding"
                    else int(value.removeprefix("pre_block_"))
                ),
            )
            heatmap = pd.DataFrame(
                np.eye(len(boundaries)),
                index=boundaries,
                columns=boundaries,
            )
            for record in primary:
                heatmap.loc[record["layer_from"], record["layer_to"]] = record["mean"]
                heatmap.loc[record["layer_to"], record["layer_from"]] = record["mean"]
            heatmap.to_csv(run_dir / "layer_point_agreement_matrix.csv")
            plt.figure(figsize=(11, 9))
            sns.heatmap(heatmap, vmin=-1, vmax=1, cmap="vlag")
            plt.title("Random-point definition agreement across layers")
            plt.xlabel("Patched boundary")
            plt.ylabel("Patched boundary")
            plt.tight_layout()
            plt.savefig(
                run_dir / "figures" / "layer_point_agreement_heatmap.png",
                dpi=180,
            )
            plt.close()
        by_depth_rows: list[dict[str, Any]] = []
        target_boundaries = sorted(
            {
                record["layer_to"]
                for record in records
                if record.get("layer_from") == "embedding"
                and record.get("scope") == "all"
            },
            key=lambda value: int(value.removeprefix("pre_block_")),
        )
        for boundary in target_boundaries:
            matching = {
                (record["metric"], record["category"]): record
                for record in records
                if record.get("scope") == "all"
                and record.get("layer_from") == "embedding"
                and record.get("layer_to") == boundary
            }
            scoped_rows = [
                row for row in point_rows if row["boundary"] == boundary
            ]
            intra = matching.get(
                ("layer_definition_cosine", "intra_point"), {}
            )
            inter = matching.get(
                ("layer_definition_cosine", "inter_point"), {}
            )
            gap = matching.get(
                ("layer_definition_cosine_gap", "intra_minus_inter"), {}
            )
            retrieval_record = matching.get(
                ("layer_definition_retrieval_accuracy", "top_1"), {}
            )
            by_depth_rows.append(
                {
                    "boundary": boundary,
                    "layer": int(boundary.removeprefix("pre_block_")),
                    "same_point_cosine": intra.get("mean", float("nan")),
                    "different_point_cosine": inter.get("mean", float("nan")),
                    "cosine_gap": gap.get("mean", float("nan")),
                    "retrieval_accuracy": retrieval_record.get(
                        "mean", float("nan")
                    ),
                    "retrieval_chance": retrieval_record.get(
                        "chance", float("nan")
                    ),
                    "malformed_rate": float(
                        np.mean([_is_malformed(row) for row in scoped_rows])
                    ),
                    "valid_points": int(intra.get("count", 0)),
                }
            )
        by_depth = pd.DataFrame(by_depth_rows)
        by_depth.to_csv(run_dir / "layer_point_by_depth.csv", index=False)
        if not by_depth.empty:
            selected_layers = {
                0,
                4,
                8,
                12,
                16,
                20,
                24,
                28,
                32,
                int(by_depth["layer"].max()),
            }
            paper_table = by_depth.loc[
                by_depth["layer"].isin(selected_layers),
                [
                    "layer",
                    "same_point_cosine",
                    "different_point_cosine",
                    "cosine_gap",
                    "retrieval_accuracy",
                    "malformed_rate",
                ],
            ]
            paper_table.to_latex(
                run_dir / "layer_point_paper_table.tex",
                index=False,
                float_format="%.3f",
                column_format="rrrrrr",
                caption=(
                    "Cross-layer decodability of random continuous points "
                    "relative to the embedding intervention."
                ),
                label="tab:layer-points",
            )
            agreement_plot = by_depth.melt(
                id_vars=["layer"],
                value_vars=[
                    "same_point_cosine",
                    "different_point_cosine",
                    "cosine_gap",
                ],
                var_name="series",
                value_name="score",
            )
            plt.figure(figsize=(8, 4.5))
            sns.lineplot(
                data=agreement_plot,
                x="layer",
                y="score",
                hue="series",
                marker="o",
            )
            plt.title("Random-point decodability relative to embedding")
            plt.xlabel("Target pre-block layer")
            plt.ylabel("BGE-M3 cosine score")
            plt.tight_layout()
            plt.savefig(
                run_dir / "figures" / "layer_point_depth_curves.png",
                dpi=220,
            )
            plt.savefig(
                run_dir / "figures" / "layer_point_depth_curves.pdf",
            )
            plt.close()
        retrieval = pd.DataFrame(
            [
                record
                for record in records
                if record["metric"] == "layer_definition_retrieval_accuracy"
                and record.get("layer_from") == "embedding"
                and record.get("scope") == "all"
            ]
        )
        if not retrieval.empty:
            retrieval = retrieval.sort_values(
                "layer_to",
                key=lambda values: values.map(
                    lambda value: int(value.removeprefix("pre_block_"))
                ),
            )
            plt.figure(figsize=(10, 4))
            sns.lineplot(data=retrieval, x="layer_to", y="mean", marker="o")
            plt.axhline(
                float(retrieval["chance"].iloc[0]),
                color="black",
                linestyle="--",
                label="chance",
            )
            plt.xticks(rotation=60, ha="right")
            plt.title("Random-point retrieval from embedding to patched layer")
            plt.xlabel("Target boundary")
            plt.ylabel("Top-1 retrieval accuracy")
            plt.legend()
            plt.tight_layout()
            plt.savefig(
                run_dir / "figures" / "layer_point_retrieval_accuracy.png",
                dpi=180,
            )
            plt.close()
        family_depth = pd.DataFrame(
            [
                {
                    "point_family": record["scope"].removeprefix("kind:"),
                    "layer": int(
                        record["layer_to"].removeprefix("pre_block_")
                    ),
                    "cosine_gap": record["mean"],
                }
                for record in records
                if record["metric"] == "layer_definition_cosine_gap"
                and record["category"] == "intra_minus_inter"
                and record.get("layer_from") == "embedding"
                and record.get("scope", "").startswith("kind:")
            ]
        )
        family_depth.to_csv(
            run_dir / "layer_point_family_by_depth.csv", index=False
        )
        if not family_depth.empty:
            plt.figure(figsize=(8, 4.5))
            sns.lineplot(
                data=family_depth,
                x="layer",
                y="cosine_gap",
                hue="point_family",
                marker="o",
            )
            plt.title("Cross-layer decodability by random-point family")
            plt.xlabel("Target pre-block layer")
            plt.ylabel("Same-point minus different-point cosine")
            plt.tight_layout()
            plt.savefig(
                run_dir / "figures" / "layer_point_family_comparison.png",
                dpi=220,
            )
            plt.savefig(
                run_dir / "figures" / "layer_point_family_comparison.pdf",
            )
            plt.close()

    metrics_frame = pd.DataFrame(metrics)
    metrics_frame.to_csv(run_dir / "metrics.csv", index=False)
    summary["metrics"] = metrics
    save_json(summary, run_dir / "analysis_summary.json")
    return summary
