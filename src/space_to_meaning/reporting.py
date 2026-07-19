from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .io import append_jsonl, read_jsonl
from .model import InjectedLanguageModel


def _trajectory_prompt(rows: list[dict[str, Any]]) -> str:
    by_alpha: dict[float, list[str]] = defaultdict(list)
    for row in rows:
        by_alpha[float(row["alpha"])].append(row["text"])
    sections: list[str] = []
    for alpha in sorted(by_alpha):
        descriptions = "\n".join(
            f"- {text}" for text in by_alpha[alpha] if text.strip()
        )
        sections.append(f"Position alpha={alpha:g}:\n{descriptions}")
    joined = "\n\n".join(sections)
    return f"""You are analyzing descriptions generated along a trajectory in a
language model's embedding space. The same displacement was applied repeatedly
while only alpha changed.

{joined}

Analyze only the evidence above. Explain:
1. what changes progressively as alpha increases;
2. what remains invariant;
3. the most concise natural-language characterization of the transformation.
If there is no coherent trend, say so explicitly. End with `Transformation: ...`."""


def _synthesis_prompt(direction_id: str, reports: list[str]) -> str:
    rendered = "\n\n".join(
        f"Trajectory {index + 1}:\n{report}"
        for index, report in enumerate(reports)
    )
    return f"""The following independent reports concern parallel trajectories
transformed by the same unknown vector direction ({direction_id}).

{rendered}

Identify the transformation shared across anchors. Separate strong recurring
evidence from anchor-specific effects. If the reports do not support one common
transformation, state that clearly. End with `Shared transformation: ...`."""


def run_reporting(
    subject: InjectedLanguageModel,
    config: dict[str, Any],
    run_dir: Path,
) -> int:
    trajectory_path = run_dir / "trajectory_generations.jsonl"
    if not trajectory_path.exists():
        raise FileNotFoundError("Trajectory generations are required before reporting.")
    rows = read_jsonl(trajectory_path)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["anchor_id"], row["direction_id"])].append(row)

    output_path = run_dir / "reports.jsonl"
    existing = read_jsonl(output_path) if output_path.exists() else []
    completed = {
        (row["report_type"], row.get("anchor_id"), row["direction_id"])
        for row in existing
    }
    report_config = config["reporting"]
    base_seed = int(config["experiment"]["seed"]) + 2_000_000
    generated = 0

    for index, ((anchor_id, direction_id), group_rows) in enumerate(sorted(groups.items())):
        key = ("trajectory", anchor_id, direction_id)
        if key in completed:
            continue
        report = subject.generate_text(
            _trajectory_prompt(group_rows),
            seed=base_seed + index,
            temperature=float(report_config.get("temperature", 0.2)),
            max_new_tokens=int(report_config.get("max_new_tokens", 320)),
        )
        append_jsonl(
            output_path,
            {
                "report_type": "trajectory",
                "anchor_id": anchor_id,
                "direction_id": direction_id,
                "text": report,
            },
        )
        generated += 1

    all_reports = read_jsonl(output_path)
    by_direction: dict[str, list[str]] = defaultdict(list)
    for row in all_reports:
        if row["report_type"] == "trajectory":
            by_direction[row["direction_id"]].append(row["text"])
    completed = {
        (row["report_type"], row.get("anchor_id"), row["direction_id"])
        for row in all_reports
    }
    for index, (direction_id, reports) in enumerate(sorted(by_direction.items())):
        key = ("synthesis", None, direction_id)
        if key in completed:
            continue
        synthesis = subject.generate_text(
            _synthesis_prompt(direction_id, reports),
            seed=base_seed + 100_000 + index,
            temperature=float(report_config.get("temperature", 0.2)),
            max_new_tokens=int(report_config.get("max_new_tokens", 320)),
        )
        append_jsonl(
            output_path,
            {
                "report_type": "synthesis",
                "direction_id": direction_id,
                "text": synthesis,
            },
        )
        generated += 1
    return generated
