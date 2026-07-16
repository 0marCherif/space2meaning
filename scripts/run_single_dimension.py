#!/usr/bin/env python3
"""Run a compact qualitative sweep along one embedding-space direction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from space2meaning.experiment import (
    axis_sigma,
    build_inputs_embeds,
    ensure_single_token_anchors,
    greedy_generate_from_embeds,
    load_model,
    make_axis_point,
    nearest_tokens,
    prompt_ids_with_slot,
    select_high_variance_axis,
)


DEFAULT_ANCHORS = ["freedom", "justice", "love", "time", "truth", "beauty"]
DEFAULT_MULTIPLIERS = [-64, -32, -16, -8, -4, -2, 0, 2, 4, 8, 16, 32, 64]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--judge-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--axis", type=int)
    parser.add_argument("--anchors", nargs="+", default=DEFAULT_ANCHORS)
    parser.add_argument(
        "--multipliers", nargs="+", type=float, default=DEFAULT_MULTIPLIERS
    )
    parser.add_argument("--anchor-count", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument(
        "--compare-magnitude",
        type=float,
        default=32,
        help="Compare the nearest available points at ± this many sigma.",
    )
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("outputs/pilot.json"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/single_direction_pilot.md")
    )
    return parser.parse_args()


def generate_text(model, tokenizer, text: str, max_new_tokens: int = 120) -> str:
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    ids = ids.to(model.device)
    embeds = model.get_input_embeddings()(ids)
    mask = torch.ones_like(ids)
    return greedy_generate_from_embeds(
        model, tokenizer, embeds, mask, max_new_tokens=max_new_tokens
    )


def compare_pair(
    judge_model,
    judge_tokenizer,
    anchor: str,
    negative: dict,
    positive: dict,
) -> str:
    prompt = (
        "You are comparing definitions produced from two unnamed points in a "
        "language-model embedding space. Explain the semantic transformation "
        "from Definition A to Definition B. Focus on changed attributes, tone, "
        "domain, and abstraction. If there is no coherent transformation, say so. "
        "Do not speculate about coordinates. Answer in 3-5 sentences.\n\n"
        f"Starting label (for bookkeeping only): {anchor}\n"
        f"Definition A:\n{negative['definition']}\n\n"
        f"Definition B:\n{positive['definition']}\n\n"
        "Comparison:"
    )
    return generate_text(judge_model, judge_tokenizer, prompt)


def write_report(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = payload["metadata"]
    lines = [
        "# Single-direction qualitative pilot",
        "",
        f"- Generator: `{metadata['model']}`",
        f"- Direction: coordinate axis `{metadata['axis']}`",
        f"- Coordinate σ across vocabulary: `{metadata['axis_sigma']:.6g}`",
        f"- Multipliers: `{metadata['multipliers']}`",
        f"- Anchors: `{metadata['anchors']}`",
        "",
        "The synthetic concept point is `anchor_embedding + multiplier × σ × "
        "axis_direction`; every other input-embedding coordinate is unchanged.",
        "",
    ]
    by_anchor: dict[str, list[dict]] = {}
    for result in payload["results"]:
        by_anchor.setdefault(result["anchor"], []).append(result)

    comparisons = {item["anchor"]: item for item in payload["comparisons"]}
    for anchor, results in by_anchor.items():
        lines.extend([f"## {anchor}", ""])
        for result in sorted(results, key=lambda item: item["multiplier"]):
            nearest = ", ".join(
                repr(item["token"]) for item in result["nearest_tokens"][:3]
            )
            lines.extend(
                [
                    f"### {result['multiplier']:+g}σ",
                    "",
                    result["definition"] or "_No text generated._",
                    "",
                    f"Nearest tokens: {nearest}",
                    "",
                ]
            )
        if anchor in comparisons:
            comparison = comparisons[anchor]
            lines.extend(
                [
                    f"### Judge comparison: {comparison['label']}",
                    "",
                    comparison["explanation"],
                    "",
                ]
            )

    lines.extend(
        [
            "## Interpretation boundary",
            "",
            "This is a qualitative direction-discovery run. Repeated-looking "
            "transformations are candidates for a larger multi-direction study, "
            "not established compositional directions yet.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    torch.manual_seed(0)
    model, tokenizer = load_model(args.model, args.device)
    matrix = model.get_input_embeddings().weight.detach()
    axis = args.axis if args.axis is not None else select_high_variance_axis(matrix)
    sigma = axis_sigma(matrix, axis)
    anchors = ensure_single_token_anchors(tokenizer, args.anchors)[: args.anchor_count]
    if not anchors:
        raise RuntimeError("No supplied anchors tokenize to one token")

    results = []
    for anchor in anchors:
        ids, slot, _ = prompt_ids_with_slot(tokenizer, anchor)
        anchor_id = int(ids[slot])
        base = matrix[anchor_id].detach()
        for multiplier in args.multipliers:
            point = make_axis_point(base, axis, sigma, multiplier)
            embeds, mask, _, prompt = build_inputs_embeds(
                model, tokenizer, anchor, point.vector
            )
            definition = greedy_generate_from_embeds(
                model,
                tokenizer,
                embeds,
                mask,
                max_new_tokens=args.max_new_tokens,
            )
            results.append(
                {
                    "anchor": anchor,
                    "anchor_token_id": anchor_id,
                    "multiplier": multiplier,
                    "signed_distance": point.magnitude,
                    "vector_norm": float(point.vector.float().norm().item()),
                    "changed_coordinate": float(point.vector[axis].float().item()),
                    "prompt": prompt,
                    "definition": definition,
                    "nearest_tokens": nearest_tokens(
                        matrix, point.vector, tokenizer, count=5
                    ),
                }
            )
            print(f"{anchor:>8} {multiplier:+5g}σ | {definition}")

    comparisons = []
    if not args.skip_judge:
        judge_model, judge_tokenizer = load_model(args.judge_model, args.device)
        for anchor in anchors:
            anchor_results = [item for item in results if item["anchor"] == anchor]
            negative = min(
                anchor_results,
                key=lambda item: abs(item["multiplier"] + args.compare_magnitude),
            )
            positive = min(
                anchor_results,
                key=lambda item: abs(item["multiplier"] - args.compare_magnitude),
            )
            explanation = compare_pair(
                judge_model, judge_tokenizer, anchor, negative, positive
            )
            comparisons.append(
                {
                    "anchor": anchor,
                    "a_multiplier": negative["multiplier"],
                    "b_multiplier": positive["multiplier"],
                    "label": (
                        f"{negative['multiplier']:+g}σ → "
                        f"{positive['multiplier']:+g}σ"
                    ),
                    "explanation": explanation,
                }
            )

    payload = {
        "metadata": {
            "model": args.model,
            "judge_model": None if args.skip_judge else args.judge_model,
            "model_revision": getattr(model.config, "_commit_hash", None),
            "axis": axis,
            "axis_selection": (
                "user supplied" if args.axis is not None else "maximum variance"
            ),
            "axis_sigma": sigma,
            "multipliers": args.multipliers,
            "anchors": anchors,
            "dtype": str(matrix.dtype),
            "device": str(model.device),
            "torch_version": torch.__version__,
        },
        "results": results,
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(args.report, payload)
    print(f"\nRaw results: {args.output}\nReport: {args.report}")


if __name__ == "__main__":
    main()
