# Trajectory study — object prompt

## Setup

- Prompt: `What object is X? Describe it precisely in one paragraph.`
- Run: `runs/20260828T171257Z_trajectory_prompt_object`
- Model: Qwen3-8B, seed 1729
- Data: 10 anchors × 4 directions × 5 alpha positions × 3 generations = 600 descriptions
- Reports: 40 trajectory reports and 4 direction syntheses
- Output quality: 597/600 unflagged descriptions; 44/44 valid reports

Directions are `d000` small→large, `d001` cold→hot, `d002` their averaged offset, and `d003` a norm-matched random direction.

## Quantitative result

The inter-direction semantic-delta baseline was **0.0074** (95% CI **[0.0006, 0.0144]**).

- `d000`: **0.1018** [0.0736, 0.1297], gap vs baseline **+0.0944**
- `d001`: **0.0839** [0.0526, 0.1138], gap **+0.0765**
- `d002`: **0.0329** [0.0092, 0.0571], gap **+0.0255**
- `d003`: **0.0298** [0.0008, 0.0593], gap **+0.0224**

The lexical directions are clearly above baseline. The controls have positive point estimates, but their confidence intervals overlap the baseline interval; without a direct interval or test for the gaps, this is weak evidence rather than a demonstrated control effect.

## What the trajectories look like

Cold→hot can move from ice or refrigerated objects to highly specific red-hot iron rods or pokers. Smartphones and military objects also recur as strong object-prompt priors. The generated syntheses describe cold→hot as abstract→concrete and assign nearly the same transformation to the random direction, again showing that prose reports can overstate coherence.

One of the three flagged outputs leaks `</think>`; the very low malformed rate does not materially affect the result.

## Interpretation

Object framing preserves the relational signal while translating it into tangible artifacts. The unusual positive control estimates deserve replication, but the current uncertainty does not justify claiming that the averaged or random offsets became stable object transformations.
