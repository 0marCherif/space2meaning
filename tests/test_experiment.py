from types import SimpleNamespace

import torch

from space2meaning.experiment import (
    axis_direction,
    build_inputs_embeds,
    make_axis_point,
    move_along,
    select_high_variance_axis,
)


def test_move_along_preserves_orthogonal_coordinates():
    base = torch.tensor([1.0, 2.0, 3.0, 4.0])
    direction = axis_direction(4, 2)
    moved = move_along(base, direction, 9.0)
    assert torch.equal(moved[[0, 1, 3]], base[[0, 1, 3]])
    assert moved[2].item() == 12.0


def test_move_along_normalizes_arbitrary_direction():
    base = torch.zeros(2)
    moved = move_along(base, torch.tensor([3.0, 4.0]), 10.0)
    assert torch.allclose(moved, torch.tensor([6.0, 8.0]))
    assert torch.isclose(moved.norm(), torch.tensor(10.0))


def test_make_axis_point_records_signed_distance():
    base = torch.ones(3)
    point = make_axis_point(base, axis=1, sigma=0.25, multiplier=-8)
    assert point.magnitude == -2.0
    assert torch.equal(point.vector, torch.tensor([1.0, -1.0, 1.0]))


def test_selects_maximum_variance_coordinate():
    matrix = torch.tensor(
        [
            [0.0, -10.0, 1.0],
            [0.1, 10.0, 2.0],
            [0.2, -10.0, 3.0],
        ]
    )
    assert select_high_variance_axis(matrix) == 1


class FakeTokenizer:
    eos_token_id = 99

    def __call__(self, text, add_special_tokens=False):
        values = {
            " apple": [3],
            "What does the concept": [1, 2],
            (
                "What does the concept apple mean? Define it concisely in one "
                "sentence.\nDefinition:"
            ): [1, 2, 3, 4],
        }
        return SimpleNamespace(input_ids=values[text])


class FakeModel:
    device = torch.device("cpu")

    def __init__(self):
        self.embedding = torch.nn.Embedding.from_pretrained(
            torch.arange(20, dtype=torch.float32).reshape(5, 4)
        )

    def get_input_embeddings(self):
        return self.embedding


def test_exact_embedding_replacement_is_a_noop():
    model = FakeModel()
    tokenizer = FakeTokenizer()
    ordinary, ordinary_mask, slot, _ = build_inputs_embeds(
        model, tokenizer, "apple"
    )
    replacement = model.get_input_embeddings().weight[3]
    replaced, replaced_mask, replaced_slot, _ = build_inputs_embeds(
        model, tokenizer, "apple", replacement
    )
    assert slot == replaced_slot == 2
    assert torch.equal(ordinary, replaced)
    assert torch.equal(ordinary_mask, replaced_mask)
    assert ordinary_mask.shape == (1, 4)
