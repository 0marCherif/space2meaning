"""Core operations for directional interventions in an LM input embedding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class DirectionalPoint:
    """A point reached from a base embedding along a normalized direction."""

    vector: torch.Tensor
    magnitude: float
    axis: int
    axis_sigma: float


def normalized(direction: torch.Tensor) -> torch.Tensor:
    norm = torch.linalg.vector_norm(direction)
    if norm == 0:
        raise ValueError("Direction must be non-zero")
    return direction / norm


def move_along(
    base: torch.Tensor, direction: torch.Tensor, magnitude: float
) -> torch.Tensor:
    """Move by an L2 distance while preserving all orthogonal components."""

    if base.shape != direction.shape:
        raise ValueError("Base and direction must have the same shape")
    return base + magnitude * normalized(direction)


def axis_direction(
    hidden_size: int,
    axis: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if not 0 <= axis < hidden_size:
        raise ValueError(f"Axis {axis} outside hidden size {hidden_size}")
    direction = torch.zeros(hidden_size, device=device, dtype=dtype)
    direction[axis] = 1
    return direction


def select_high_variance_axis(embedding_matrix: torch.Tensor) -> int:
    """Select a deterministic, active coordinate for the first exploration."""

    if embedding_matrix.ndim != 2:
        raise ValueError("Embedding matrix must have shape [vocabulary, hidden]")
    variances = embedding_matrix.float().var(dim=0, unbiased=False)
    return int(variances.argmax().item())


def axis_sigma(embedding_matrix: torch.Tensor, axis: int) -> float:
    return float(
        embedding_matrix[:, axis].float().std(unbiased=False).item()
    )


def make_axis_point(
    base: torch.Tensor,
    axis: int,
    sigma: float,
    multiplier: float,
) -> DirectionalPoint:
    direction = axis_direction(
        base.shape[-1], axis, device=base.device, dtype=base.dtype
    )
    magnitude = multiplier * sigma
    return DirectionalPoint(
        vector=move_along(base, direction, magnitude),
        magnitude=magnitude,
        axis=axis,
        axis_sigma=sigma,
    )


def load_model(model_name: str, device: str = "cuda"):
    """Load a causal model and tokenizer with a practical device dtype."""

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
    ).to(device)
    model.eval()
    return model, tokenizer


def prompt_ids_with_slot(tokenizer, anchor: str) -> tuple[torch.Tensor, int, str]:
    """Tokenize a plain prompt and locate its one-token concept slot."""

    prefix = "What does the concept"
    suffix = " mean? Define it concisely in one sentence.\nDefinition:"
    anchor_with_space = f" {anchor}"
    anchor_ids = tokenizer(anchor_with_space, add_special_tokens=False).input_ids
    if len(anchor_ids) != 1:
        raise ValueError(
            f"Anchor {anchor!r} is not one token in context: {anchor_ids}"
        )

    full_text = prefix + anchor_with_space + suffix
    full_ids = tokenizer(full_text, add_special_tokens=False).input_ids
    prefix_ids = tokenizer(prefix, add_special_tokens=False).input_ids
    slot = len(prefix_ids)
    if full_ids[slot : slot + 1] != anchor_ids:
        raise ValueError("Tokenizer boundary changed at the concept slot")
    return torch.tensor(full_ids, dtype=torch.long), slot, full_text


def build_inputs_embeds(
    model,
    tokenizer,
    anchor: str,
    replacement: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, str]:
    ids, slot, text = prompt_ids_with_slot(tokenizer, anchor)
    ids = ids.to(model.device)
    embeds = model.get_input_embeddings()(ids).unsqueeze(0)
    if replacement is not None:
        embeds[0, slot] = replacement.to(device=embeds.device, dtype=embeds.dtype)
    attention_mask = torch.ones(
        (1, embeds.shape[1]), dtype=torch.long, device=model.device
    )
    return embeds, attention_mask, slot, text


@torch.inference_mode()
def greedy_generate_from_embeds(
    model,
    tokenizer,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int = 48,
) -> str:
    """Greedy cached decoding whose first step accepts synthetic embeddings."""

    output = model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        use_cache=True,
    )
    past = output.past_key_values
    next_id = output.logits[:, -1].argmax(dim=-1, keepdim=True)
    generated: list[int] = []

    for _ in range(max_new_tokens):
        token = int(next_id.item())
        if token == tokenizer.eos_token_id:
            break
        generated.append(token)
        attention_mask = torch.cat(
            [
                attention_mask,
                torch.ones((1, 1), dtype=torch.long, device=model.device),
            ],
            dim=1,
        )
        output = model(
            input_ids=next_id,
            attention_mask=attention_mask,
            past_key_values=past,
            use_cache=True,
        )
        past = output.past_key_values
        next_id = output.logits[:, -1].argmax(dim=-1, keepdim=True)

    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def nearest_tokens(
    embedding_matrix: torch.Tensor,
    vector: torch.Tensor,
    tokenizer,
    count: int = 5,
) -> list[dict[str, float | int | str]]:
    """Return cosine-nearest vocabulary entries to a synthetic point."""

    matrix = embedding_matrix.float()
    query = vector.float()
    scores = torch.nn.functional.cosine_similarity(matrix, query.unsqueeze(0), dim=1)
    values, indices = torch.topk(scores, k=count)
    return [
        {
            "token_id": int(index),
            "token": tokenizer.decode([int(index)]),
            "cosine": float(value),
        }
        for value, index in zip(values.cpu(), indices.cpu(), strict=True)
    ]


def ensure_single_token_anchors(tokenizer, candidates: Iterable[str]) -> list[str]:
    anchors = []
    for candidate in candidates:
        ids = tokenizer(f" {candidate}", add_special_tokens=False).input_ids
        if len(ids) == 1:
            anchors.append(candidate)
    return anchors
