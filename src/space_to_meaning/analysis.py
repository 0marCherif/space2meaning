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

    metrics_frame = pd.DataFrame(metrics)
    metrics_frame.to_csv(run_dir / "metrics.csv", index=False)
    summary["metrics"] = metrics
    save_json(summary, run_dir / "analysis_summary.json")
    return summary
