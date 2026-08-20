from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .io import append_jsonl, read_jsonl
from .model import InjectedLanguageModel

VALID_CONDITIONS = {"raw_embedding", "matched_contextual"}
VALID_SCALE_MODES = {"raw", "match_target_norm"}


def _layer_indices(value: Any, layer_count: int) -> list[int]:
    if value == "all":
        return list(range(layer_count))
    indices = [int(index) for index in value]
    if len(indices) != len(set(indices)):
        raise ValueError("layer_patchscope.layers contains duplicate indices.")
    invalid = [index for index in indices if not 0 <= index < layer_count]
    if invalid:
        raise ValueError(
            f"Invalid layer indices {invalid}; model has layers 0..{layer_count - 1}."
        )
    return indices


def _scaled_vector(
    vector: torch.Tensor,
    reference: torch.Tensor,
    scale_mode: str,
) -> torch.Tensor:
    if scale_mode == "raw":
        return vector
    source_norm = torch.linalg.vector_norm(vector)
    reference_norm = torch.linalg.vector_norm(reference)
    if source_norm == 0:
        raise ValueError("Cannot norm-match a zero vector.")
    return vector * (reference_norm / source_norm)


def run_layer_patchscope(
    subject: InjectedLanguageModel,
    config: dict[str, Any],
    run_dir: Path,
) -> int:
    section = config.get("layer_patchscope")
    if not section:
        return 0

    tokens = [str(token) for token in section["tokens"]]
    if len(tokens) != len(set(tokens)):
        raise ValueError("layer_patchscope.tokens must be unique.")
    conditions = [str(value) for value in section.get("conditions", sorted(VALID_CONDITIONS))]
    scale_modes = [str(value) for value in section.get("scale_modes", ["raw"])]
    unknown_conditions = set(conditions) - VALID_CONDITIONS
    unknown_scales = set(scale_modes) - VALID_SCALE_MODES
    if unknown_conditions:
        raise ValueError(f"Unknown layer-patchscope conditions: {sorted(unknown_conditions)}")
    if unknown_scales:
        raise ValueError(f"Unknown layer-patchscope scale modes: {sorted(unknown_scales)}")

    layers = _layer_indices(section.get("layers", "all"), len(subject.decoder_layers))
    boundaries: list[tuple[str, int | None]] = []
    if bool(section.get("include_embedding", True)):
        boundaries.append(("embedding", None))
    boundaries.extend((f"pre_block_{index}", index) for index in layers)
    repetitions = int(section.get("generations_per_cell", 1))
    if repetitions < 1:
        raise ValueError("layer_patchscope.generations_per_cell must be positive.")

    source_template = str(
        section.get(
            "source_prompt_template",
            'Consider the word "{token}" in isolation and attend to its meaning.',
        )
    )
    if source_template.count("{token}") != 1:
        raise ValueError("source_prompt_template must contain {token} exactly once.")

    target_states = subject.capture_token_states(
        subject.config["prompt"],
        subject.config.get("placeholder_text", "X"),
    )
    output_path = run_dir / "layer_patchscope_generations.jsonl"
    completed: set[tuple[str, str, str, str, int]] = set()
    if output_path.exists():
        completed = {
            (
                row["token"],
                row["condition"],
                row["scale_mode"],
                row["boundary"],
                int(row["seed"]),
            )
            for row in read_jsonl(output_path)
        }

    base_seed = int(config["experiment"]["seed"]) + 2_000_000
    generated = 0
    for token_index, token in enumerate(tokens):
        source_prompt = source_template.format(token=token)
        contextual_states = subject.capture_token_states(source_prompt, token)
        raw_embedding = contextual_states["embedding"]
        token_id = subject.token_id_in_prompt(source_prompt, token)
        for condition_index, condition in enumerate(conditions):
            for scale_index, scale_mode in enumerate(scale_modes):
                for boundary_index, (boundary, layer_index) in enumerate(boundaries):
                    source = (
                        raw_embedding
                        if condition == "raw_embedding"
                        else contextual_states[boundary]
                    )
                    injected = _scaled_vector(
                        source,
                        target_states[boundary],
                        scale_mode,
                    )
                    for repetition in range(repetitions):
                        seed = (
                            base_seed
                            + token_index * 100_000
                            + condition_index * 20_000
                            + scale_index * 10_000
                            + boundary_index * 100
                            + repetition
                        )
                        key = (token, condition, scale_mode, boundary, seed)
                        if key in completed:
                            continue
                        if layer_index is None:
                            text = subject.describe(injected, seed)
                        else:
                            text = subject.describe_at_layer(
                                injected, layer_index, seed
                            )
                        append_jsonl(
                            output_path,
                            {
                                "experiment": "layer_patchscope",
                                "token": token,
                                "token_id": token_id,
                                "condition": condition,
                                "scale_mode": scale_mode,
                                "boundary": boundary,
                                "layer_index": layer_index,
                                "boundary_order": boundary_index,
                                "source_prompt": (
                                    source_prompt
                                    if condition == "matched_contextual"
                                    else None
                                ),
                                "source_norm": float(
                                    torch.linalg.vector_norm(source).item()
                                ),
                                "target_reference_norm": float(
                                    torch.linalg.vector_norm(
                                        target_states[boundary]
                                    ).item()
                                ),
                                "injected_norm": float(
                                    torch.linalg.vector_norm(injected).item()
                                ),
                                "repetition": repetition,
                                "seed": seed,
                                "text": text,
                            },
                        )
                        generated += 1
    return generated
