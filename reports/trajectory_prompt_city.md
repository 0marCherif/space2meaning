# Trajectory study — city prompt

## Setup

- Prompt: `What city is X? Describe it precisely in one paragraph.`
- Run: `runs/20260828T150256Z_trajectory_prompt_city`
- Model: Qwen3-8B, seed 1729
- Data: 10 anchors × 4 directions × 5 alpha positions × 3 generations = 600 descriptions
- Reports: 40 trajectory reports and 4 direction syntheses
- Output quality: 600/600 valid descriptions; 44/44 valid reports

Directions are `d000` small→large, `d001` cold→hot, `d002` their averaged offset, and `d003` a norm-matched random direction.

## Quantitative result

The inter-direction semantic-delta baseline was **0.0113** (95% CI **[0.0010, 0.0216]**).

- `d000`: **0.0893** [0.0484, 0.1284], gap vs baseline **+0.0780**
- `d001`: **0.1362** [0.0981, 0.1737], gap **+0.1249**
- `d002`: **0.0236** [-0.0095, 0.0556], gap **+0.0123**
- `d003`: **0.0131** [-0.0334, 0.0589], gap **+0.0018**

Both lexical offsets are well separated from the baseline; neither control is.

## What the trajectories look like

Small→large is often rendered as movement from small or fictional towns toward a canonical major city. Paris is a strong prompt prior and appears repeatedly, rather than the model consistently stating an explicit size transformation. Cold→hot also remains highly aligned, but it is expressed through city descriptions, climate associations, or improved specificity.

All four generated direction syntheses describe a progression from incomplete or malformed city queries toward coherent city descriptions. Because this same narrative appears for the random control, it is less discriminative than the sentence-embedding metric.

## Interpretation

The geometric signal remains visible under a city constraint, while the words used to explain it are dominated by city priors such as Paris, fictional towns, and query repair. The prompt acts as a semantic lens over the displacement rather than merely revealing a fixed label already attached to it.
