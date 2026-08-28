# Trajectory study — concept prompt

## Setup

- Prompt: `What concept is X? Describe it precisely in one paragraph.`
- Run: `runs/20260828T154305Z_trajectory_prompt_concept`
- Model: Qwen3-8B, seed 1729
- Data: 10 anchors × 4 directions × 5 alpha positions × 3 generations = 600 descriptions
- Reports: 40 trajectory reports and 4 direction syntheses
- Output quality: 600/600 valid descriptions; 44/44 valid reports

Directions are `d000` small→large, `d001` cold→hot, `d002` their averaged offset, and `d003` a norm-matched random direction.

## Quantitative result

The inter-direction semantic-delta baseline was **0.0187** (95% CI **[0.0126, 0.0247]**).

- `d000`: **0.1363** [0.0980, 0.1722], gap vs baseline **+0.1177**
- `d001`: **0.1380** [0.1051, 0.1709], gap **+0.1194**
- `d002`: **0.0254** [0.0059, 0.0461], gap **+0.0068**
- `d003`: **0.0103** [-0.0147, 0.0340], gap **−0.0083**

This framing gives the strongest small→large result of the five new prompts. The two lexical offsets are robust; the controls remain near baseline.

## What the trajectories look like

Some cold→hot trajectories decode the endpoints directly: repeated definitions of cold at negative alpha and physical or metaphorical heat at positive alpha. Small→large is less literal. It is frequently verbalized as a move from concrete or quantitative concepts toward abstract, philosophical ones.

The generated syntheses likewise emphasize increasing abstraction for the lexical and averaged directions, while assigning the opposite abstract→concrete story to the random direction. These summaries are useful qualitative clues, but do not establish abstraction as the offset's intrinsic meaning.

## Interpretation

“Concept” is the closest of these prompts to the original unconstrained word-meaning framing, and it preserves both directions strongly. Yet it still changes their narrated meaning. The result fits a stable displacement whose natural-language realization is selected by the requested conceptual frame.
