from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from space_to_meaning.cli import build_parser
from space_to_meaning.io import read_jsonl
from space_to_meaning.layer_patchscope import _layer_indices, run_layer_patchscope
from space_to_meaning.layer_points import run_layer_points
from space_to_meaning.model import InjectedLanguageModel, PreparedPrompt


class FakeCausalModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 3)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList(
            [torch.nn.Identity(), torch.nn.Identity()]
        )

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embedding

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_cache: bool,
    ) -> SimpleNamespace:
        del attention_mask, use_cache
        hidden = self.embedding(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden)
        return SimpleNamespace(logits=hidden)


def _fake_injected_model() -> InjectedLanguageModel:
    subject = InjectedLanguageModel.__new__(InjectedLanguageModel)
    subject.model = FakeCausalModel()
    subject.config = {"prompt": "X", "placeholder_text": "X"}
    subject.prompt = PreparedPrompt(
        rendered="X",
        input_ids=torch.tensor([[1, 2]]),
        attention_mask=torch.ones((1, 2), dtype=torch.long),
        placeholder_position=1,
        placeholder_token_id=2,
        placeholder_token="X",
    )
    return subject


def test_residual_hook_replaces_only_prompt_placeholder_and_is_removed() -> None:
    subject = _fake_injected_model()
    layer = subject.decoder_layers[0]
    original = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
    replacement = torch.tensor([9.0, 8.0, 7.0], dtype=torch.float64)
    with subject._residual_injection(replacement, 0):
        patched = layer(original)
        second = layer(original)
    assert torch.equal(patched[0, 0], original[0, 0])
    assert torch.equal(patched[0, 1], replacement.float())
    assert torch.equal(second, original)
    assert torch.equal(layer(original), original)


def test_capture_states_uses_explicit_pre_block_boundaries() -> None:
    subject = _fake_injected_model()
    subject._prepare_prompt = lambda _text, _token: subject.prompt
    states = subject.capture_token_states("X", "X")
    assert list(states) == ["embedding", "pre_block_0", "pre_block_1"]
    expected = subject.embedding_weight[2].detach().float()
    assert torch.equal(states["embedding"], expected)
    assert torch.equal(states["pre_block_0"], expected)
    assert torch.equal(states["pre_block_1"], expected)


class FakeSweepSubject:
    def __init__(self) -> None:
        self.decoder_layers = [object(), object()]
        self.config = {"prompt": "X", "placeholder_text": "X"}

    def token_embedding(self, token: str) -> torch.Tensor:
        return torch.tensor([1.0, 2.0]) if token == "small" else torch.tensor([2.0, 1.0])

    def token_id(self, token: str) -> int:
        return {"small": 1, "large": 2}[token]

    def token_id_in_prompt(self, prompt_text: str, token: str) -> int:
        del prompt_text
        return self.token_id(token)

    def capture_token_states(
        self, prompt_text: str, token_text: str
    ) -> dict[str, torch.Tensor]:
        del prompt_text
        base = self.token_embedding(token_text) if token_text != "X" else torch.ones(2)
        return {
            "embedding": base,
            "pre_block_0": base * 2,
            "pre_block_1": base * 3,
        }

    def describe(self, vector: torch.Tensor, seed: int, **_overrides: object) -> str:
        return f"embedding {seed} {vector.tolist()}"

    def describe_at_layer(
        self,
        vector: torch.Tensor,
        layer_index: int,
        seed: int,
        **_overrides: object,
    ) -> str:
        return f"layer {layer_index} {seed} {vector.tolist()}"


def test_sweep_is_deterministic_and_resumable(tmp_path: Path) -> None:
    config = {
        "experiment": {"seed": 7},
        "layer_patchscope": {
            "tokens": ["small", "large"],
            "conditions": ["raw_embedding", "matched_contextual"],
            "scale_modes": ["raw"],
            "include_embedding": True,
            "layers": [0, 1],
            "generations_per_cell": 2,
            "source_prompt_template": 'The word is "{token}".',
        },
    }
    subject = FakeSweepSubject()
    assert run_layer_patchscope(subject, config, tmp_path) == 24
    rows = read_jsonl(tmp_path / "layer_patchscope_generations.jsonl")
    seeds = [row["seed"] for row in rows]
    assert len(seeds) == len(set(seeds))
    assert run_layer_patchscope(subject, config, tmp_path) == 0
    assert [row["seed"] for row in rows] == seeds


def test_layer_indices_are_validated() -> None:
    assert _layer_indices("all", 3) == [0, 1, 2]
    with pytest.raises(ValueError, match="duplicate"):
        _layer_indices([0, 0], 2)
    with pytest.raises(ValueError, match="Invalid"):
        _layer_indices([2], 2)


def test_random_point_layer_sweep_is_resumable(tmp_path: Path) -> None:
    torch.save(
        {
            "vectors": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            "metadata": [
                {"point_id": "p0", "kind": "random_sphere"},
                {"point_id": "p1", "kind": "random_gaussian_diag"},
            ],
        },
        tmp_path / "points.pt",
    )
    config = {
        "experiment": {"seed": 9},
        "layer_points": {
            "point_kinds": ["random_sphere", "random_gaussian_diag"],
            "layers": "all",
            "include_embedding": True,
            "generations_per_cell": 1,
            "temperature": 0.0,
        },
    }
    subject = FakeSweepSubject()
    assert run_layer_points(subject, config, tmp_path) == 6
    rows = read_jsonl(tmp_path / "layer_point_generations.jsonl")
    assert {row["point_id"] for row in rows} == {"p0", "p1"}
    assert {row["boundary"] for row in rows} == {
        "embedding",
        "pre_block_0",
        "pre_block_1",
    }
    assert run_layer_points(subject, config, tmp_path) == 0


def test_layer_patchscope_cli_dispatches() -> None:
    args = build_parser().parse_args(
        ["layer-patchscope", "--config", "configs/smoke.yaml"]
    )
    assert args.command == "layer-patchscope"
    point_args = build_parser().parse_args(
        ["layer-points", "--config", "configs/layer_points_qwen.yaml"]
    )
    assert point_args.command == "layer-points"
