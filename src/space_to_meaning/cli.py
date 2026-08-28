from __future__ import annotations

import argparse
import gc
import platform
from pathlib import Path
from typing import Any

import torch
import transformers

from .analysis import run_analysis
from .io import create_run_dir, load_config, save_json, set_seed
from .layer_patchscope import run_layer_patchscope
from .layer_points import run_layer_points
from .model import InjectedLanguageModel
from .reporting import run_reporting
from .sampling import prepare_vectors
from .stability import run_stability
from .trajectories import run_trajectories


def _metadata(subject: InjectedLanguageModel) -> dict[str, Any]:
    gpu = None
    if torch.cuda.is_available():
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        }
    return {
        **subject.metadata(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": gpu,
    }


def _initialize(config_path: str) -> tuple[dict[str, Any], Path, InjectedLanguageModel]:
    config = load_config(config_path)
    set_seed(int(config["experiment"]["seed"]))
    run_dir = create_run_dir(config)
    subject = InjectedLanguageModel(config["model"])
    lexical_pairs = config["sampling"].get("lexical_pairs", [])
    validation = (
        subject.validate_token_substitution(lexical_pairs[0][0])
        if lexical_pairs
        else {}
    )
    if validation.get("substitution_max_abs_logit_difference", 0.0) > 1e-3:
        raise RuntimeError(
            "Embedding substitution failed the native-token equivalence check: "
            f"{validation}"
        )
    vector_summary = prepare_vectors(subject, config, run_dir)
    save_json(
        {**_metadata(subject), **validation, **vector_summary},
        run_dir / "metadata.json",
    )
    print(f"Run directory: {run_dir.resolve()}")
    return config, run_dir, subject


def _release(subject: InjectedLanguageModel) -> None:
    del subject.model
    del subject
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def command_inspect(args: argparse.Namespace) -> None:
    _, run_dir, subject = _initialize(args.config)
    print((run_dir / "metadata.json").read_text())
    _release(subject)


def command_stability(args: argparse.Namespace) -> None:
    config, run_dir, subject = _initialize(args.config)
    count = run_stability(subject, config, run_dir)
    print(f"Generated {count} stability descriptions.")
    _release(subject)


def command_trajectories(args: argparse.Namespace) -> None:
    config, run_dir, subject = _initialize(args.config)
    count = run_trajectories(subject, config, run_dir)
    print(f"Generated {count} trajectory descriptions.")
    _release(subject)


def command_layer_patchscope(args: argparse.Namespace) -> None:
    config, run_dir, subject = _initialize(args.config)
    count = run_layer_patchscope(subject, config, run_dir)
    print(f"Generated {count} layer-patchscope descriptions.")
    _release(subject)


def command_layer_points(args: argparse.Namespace) -> None:
    config, run_dir, subject = _initialize(args.config)
    count = run_layer_points(subject, config, run_dir)
    print(f"Generated {count} layer-point descriptions.")
    _release(subject)


def command_report(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    config = load_config(run_dir / "config.yaml")
    subject = InjectedLanguageModel(config["model"])
    count = run_reporting(subject, config, run_dir)
    print(f"Generated {count} reports.")
    _release(subject)


def command_analyze(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    config = load_config(run_dir / "config.yaml")
    summary = run_analysis(config, run_dir)
    print(summary)


def command_all(args: argparse.Namespace) -> None:
    config, run_dir, subject = _initialize(args.config)
    stability_count = run_stability(subject, config, run_dir)
    trajectory_count = run_trajectories(subject, config, run_dir)
    layer_count = run_layer_patchscope(subject, config, run_dir)
    layer_point_count = run_layer_points(subject, config, run_dir)
    report_count = run_reporting(subject, config, run_dir)
    print(
        f"Generated {stability_count} stability descriptions, "
        f"{trajectory_count} trajectory descriptions, "
        f"{layer_count} layer-patchscope descriptions, and {report_count} reports."
        f" Generated {layer_point_count} layer-point descriptions."
    )
    _release(subject)
    summary = run_analysis(config, run_dir)
    print(f"Completed run: {run_dir.resolve()}")
    print(summary)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="space-to-meaning")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command, function in (
        ("inspect", command_inspect),
        ("stability", command_stability),
        ("trajectories", command_trajectories),
        ("layer-patchscope", command_layer_patchscope),
        ("layer-points", command_layer_points),
        ("all", command_all),
    ):
        child = subparsers.add_parser(command)
        child.add_argument("--config", required=True)
        child.set_defaults(function=function)
    for command, function in (
        ("report", command_report),
        ("analyze", command_analyze),
    ):
        child = subparsers.add_parser(command)
        child.add_argument("--run-dir", required=True)
        child.set_defaults(function=function)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
