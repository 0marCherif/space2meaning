from __future__ import annotations

import json
import random
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open() as handle:
        return yaml.safe_load(handle)


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    with Path(path).open("w") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def create_run_dir(config: dict[str, Any]) -> Path:
    experiment = config["experiment"]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(experiment["output_root"]) / f"{stamp}_{experiment['name']}"
    suffix = 1
    while run_dir.exists():
        run_dir = run_dir.with_name(f"{run_dir.name}_{suffix}")
        suffix += 1
    run_dir.mkdir(parents=True)
    (run_dir / "figures").mkdir()
    save_yaml(config, run_dir / "config.yaml")
    return run_dir


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    with Path(path).open("a") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    with Path(path).open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def save_json(data: Any, path: str | Path) -> None:
    with Path(path).open("w") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
