# space2meaning

Explore what transformations a language model applies when an unnamed concept
is moved through its input-embedding space.

Instead of placing text in:

> What does the concept [X] mean?

the experiment inserts a vector directly into the model's input embeddings. A
run starts from a familiar token embedding `p`, chooses a direction `d`, and
asks for definitions along:

```text
p(m) = p + m d
```

The first pilot uses one coordinate axis for `d`. The code accepts normalized
dense directions too, so a later experiment can test `p + αd₁ + βd₂`.

## First qualitative result

The initial run used `Qwen/Qwen2.5-0.5B-Instruct`, three starting points
(`freedom`, `justice`, and `love`), and coordinate 490—the coordinate with the
largest variance across the vocabulary. Distance is measured in that
coordinate's vocabulary standard deviation.

The output is stable around each starting concept through roughly `±16σ`. At
`-32σ`, all three starting points converge on definitions of **meaning,
interpretation, and context**. At `+32σ`, they instead converge on
**symbols, numbers, measurement, and mathematics**:

- `freedom → one`, described as a unit of measurement
- `justice → u`, described as the number 1
- `love → e`, incorrectly described as π

This makes axis 490 a candidate transformation from
**interpretation/context → symbolic quantification** in a particular magnitude
window. The behavior is not monotonic: at `±64σ`, outputs become less coherent
and nearest vocabulary tokens become unusual. The useful signal is therefore
the repeated cross-anchor transition around `±32σ`, not simply the most distant
point.

See [`reports/single_direction_pilot.md`](reports/single_direction_pilot.md)
for all generated definitions, nearest tokens, and the lightweight judge's
pairwise explanations. Raw machine-readable output is written to
`outputs/pilot.json` and intentionally ignored by git.

## Run it

Python 3.11+ and a CUDA GPU are recommended.

```bash
uv sync --extra dev
uv run pytest -q
uv run python scripts/run_single_dimension.py
```

Useful options:

```bash
# Select another coordinate and custom positions.
uv run python scripts/run_single_dimension.py \
  --axis 100 \
  --multipliers -64 -32 -16 0 16 32 64

# Fast generation-only run without the comparison model.
uv run python scripts/run_single_dimension.py --skip-judge
```

The default generator is Qwen2.5-0.5B-Instruct and the qualitative comparison
model is Qwen2.5-1.5B-Instruct. Model revisions, dtype, axis, scale, token IDs,
nearest tokens, vector norms, outputs, and comparisons are saved in the raw
result.

## Method

1. Tokenize the complete prompt and locate a single-token concept slot.
2. Replace only that slot's input embedding.
3. Keep all coordinates fixed except the selected direction.
4. Greedily decode each position so changes come from the point, not sampling.
5. Repeat the same direction from several starting embeddings.
6. Compare the negative and positive positions without revealing the axis.

The tests verify exact orthogonal-coordinate preservation, signed movement
distance, deterministic axis selection, prompt-slot placement, and equality
between an ordinary embedding and an exact no-op replacement.

## Next experiment

Search more directions and retain those that produce repeatable
cross-starting-point transformations. Then test composition directly:

```text
p
p + αd₁
p + βd₂
p + αd₁ + βd₂
```

The key question is whether the combined point produces a recognizable
combination of the two separately observed transformations.