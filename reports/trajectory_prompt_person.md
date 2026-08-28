# Trajectory study — person prompt

## Setup

- Prompt: `What person is X? Describe them precisely in one paragraph.`
- Run: `runs/20260828T163208Z_trajectory_prompt_person`
- Model: Qwen3-8B, seed 1729
- Data: 10 anchors × 4 directions × 5 alpha positions × 3 generations = 600 descriptions
- Reports: 40 trajectory reports and 4 direction syntheses
- Output quality: 598/600 unflagged descriptions; 44/44 valid reports

Directions are `d000` small→large, `d001` cold→hot, `d002` their averaged offset, and `d003` a norm-matched random direction.

## Quantitative result

The inter-direction semantic-delta baseline was **0.0157** (95% CI **[0.0077, 0.0237]**).

- `d000`: **0.0968** [0.0612, 0.1313], gap vs baseline **+0.0812**
- `d001`: **0.1490** [0.1110, 0.1855], gap **+0.1333**
- `d002`: **−0.0006** [-0.0222, 0.0205], gap **−0.0163**
- `d003`: **−0.0049** [-0.0397, 0.0327], gap **−0.0205**

Cold→hot is strongest in this framing. Both controls fall below the inter-direction baseline.

## What the trajectories look like

The person prompt produces a particularly clear category-specific reinterpretation. At negative alpha, a “cold” person is detached, aloof, or unempathic. At positive alpha, a “hot” person is attractive, confident, or charismatic. Physical temperature has become social affect and attractiveness.

Ambiguous middle positions often trigger clarification or Qwen self-identification. The generated syntheses describe cold→hot as a move from abstract or incomplete person descriptions toward concrete portrayals, while small→large is framed as increasingly abstract or self-referential.

## Interpretation

This is the cleanest evidence that stable geometry does not imply a unique verbal meaning. The cold→hot offset remains highly reproducible, but the person prompt systematically resolves its polysemy into personality and attractiveness. Prompt and vector jointly determine the decoded meaning.
