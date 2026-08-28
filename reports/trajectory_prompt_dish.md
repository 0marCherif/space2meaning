# Trajectory study — dish prompt

## Setup

- Prompt: `What dish is X? Describe it precisely in one paragraph.`
- Run: `runs/20260828T141844Z_trajectory_prompt_dish`
- Model: Qwen3-8B, seed 1729
- Data: 10 anchors × 4 directions × 5 alpha positions × 3 generations = 600 descriptions
- Reports: 40 trajectory reports and 4 direction syntheses
- Output quality: 600/600 valid descriptions; 44/44 valid reports

Directions are `d000` small→large, `d001` cold→hot, `d002` their averaged offset, and `d003` a norm-matched random direction.

## Quantitative result

The inter-direction semantic-delta baseline was **0.0178** (95% CI **[0.0112, 0.0245]**).

- `d000`: **0.0725** [0.0442, 0.1003], gap vs baseline **+0.0546**
- `d001`: **0.1021** [0.0707, 0.1321], gap **+0.0842**
- `d002`: **0.0239** [0.0004, 0.0476], gap **+0.0060**
- `d003`: **0.0079** [-0.0160, 0.0326], gap **−0.0100**

The two lexical directions remain clearly more consistent across anchors than mixed directions. The averaged and random controls do not.

## What the trajectories look like

The strongest literal result is the cold→hot direction. One trajectory begins with descriptions of chilled foods, passes through unstable culinary names, and ends with descriptions of spicy or high-temperature dishes. Other trajectories frequently interpret the injected point as an incomplete dish query and answer by repairing or clarifying it.

The generated syntheses characterize `d000` and `d001` as shifts from ambiguous or non-culinary responses toward coherent, specific dishes. They narrate a similar improvement for the random direction, despite its negative quantitative gap. This is a warning that the prose reporter tends to impose a generic “increasing coherence” story.

## Interpretation

The embedding offsets survive a culinary lens, especially cold→hot, but their expression is prompt-conditioned: temperature becomes chilled, spicy, or hot food. The results support consistent relational structure, not a single context-free verbal meaning for the direction.
