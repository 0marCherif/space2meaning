"""Flatten a run's trajectory generations into a manual-review CSV.

One row per generated description, ordered by anchor, direction, alpha and
repetition, with a human-readable position label such as `(p0003+2*d001)`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

FIELDNAMES = [
    "position",
    "n",
    "description",
    "anchor_id",
    "anchor_kind",
    "direction_id",
    "direction",
    "alpha",
    "seed",
]


def direction_label(row: dict[str, Any]) -> str:
    kind = row.get("kind")
    if kind == "lexical_single":
        return f"{row['source']}->{row['target']}"
    if kind == "random_unit":
        return f"random_{row['random_index']}"
    return str(kind)


def position_label(anchor_id: str, direction_id: str, step: int) -> str:
    if step == 0:
        return f"({anchor_id})"
    sign = "+" if step > 0 else "-"
    return f"({anchor_id}{sign}{abs(step)}*{direction_id})"


def export(run_dir: Path, output_path: Path) -> int:
    rows = [
        json.loads(line)
        for line in (run_dir / "trajectory_generations.jsonl").read_text().splitlines()
        if line.strip()
    ]
    # Group each direction's trajectories together so a reviewer reads one
    # direction across all anchors before moving to the next.
    rows.sort(
        key=lambda row: (
            row["direction_id"],
            row["anchor_id"],
            float(row["alpha"]),
            int(row["seed"]),
        )
    )
    positive = [float(row["alpha"]) for row in rows if float(row["alpha"]) > 0]
    if not positive:
        raise ValueError("No positive alpha found; cannot infer the step size.")
    unit = min(positive)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig keeps the accented model output readable when opened in Excel.
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            alpha = float(row["alpha"])
            step = round(alpha / unit)
            writer.writerow(
                {
                    "position": position_label(
                        row["anchor_id"], row["direction_id"], step
                    ),
                    "n": step,
                    # Collapse whitespace so every description stays on one
                    # spreadsheet row.
                    "description": " ".join(row["text"].split()),
                    "anchor_id": row["anchor_id"],
                    "anchor_kind": row["anchor_kind"],
                    "direction_id": row["direction_id"],
                    "direction": direction_label(row),
                    "alpha": alpha,
                    "seed": int(row["seed"]),
                }
            )
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    count = export(Path(args.run_dir), Path(args.output))
    print(f"Wrote {count} rows to {args.output}")


if __name__ == "__main__":
    main()
