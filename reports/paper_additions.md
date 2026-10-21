# What to add to the paper

Short version: the deeper-layer H2 experiments are negative, but they are informative
negatives that answer questions the paper currently leaves open. Separately, the five-prompt
replication of H2 is a positive result that is **not in the paper yet** and is the
strongest addition available.

## 1. Add: H2 replicates across five prompts (positive, high value)

Source: `reports/trajectory_prompt_*.md`. Not currently mentioned in `paper/main.tex`.
The Limitations/Discussion sections explicitly name "prompt paraphrases" as a missing test.

Mean cross-anchor semantic-delta cosine (10 anchors x 4 directions x 5 alphas x 3 generations
per prompt, 600 descriptions each):

| Prompt | `small→large` | `cold→hot` | averaged | random | baseline |
|---|---:|---:|---:|---:|---:|
| word-meaning (pilot) | 0.125 | 0.181 | 0.016 | 0.012 | 0.025 |
| city | 0.089 | 0.136 | 0.024 | 0.013 | 0.011 |
| concept | 0.136 | 0.138 | 0.025 | 0.010 | 0.019 |
| dish | 0.073 | 0.102 | 0.024 | 0.008 | 0.018 |
| object | 0.102 | 0.084 | 0.033 | 0.030 | 0.007 |
| person | 0.097 | 0.149 | -0.001 | -0.005 | 0.016 |

What it supports: both lexical directions exceed the baseline under all six framings, while the
averaged and random directions mostly do not. This addresses the worry that the pilot result
is a quirk of one prompt. Honest caveats to state: in the object prompt the controls have
positive point estimates (0.033, 0.030) whose intervals overlap the baseline, and there are no
direct tests of the gaps; texts are dominated by prompt priors (e.g. Paris for the city prompt).

Suggested placement: new Results subsection "Direction consistency survives prompt changes",
plus a sentence in the abstract; remove "prompt paraphrases" from the unmet-controls list, or
narrow it to "semantically different paraphrases".

## 2. Add: H2 does not survive deeper injection (negative, answers an open control)

Source: `reports/layer_trajectories_h2.md`. Same anchors/directions as the pilot, injection
before block 10/20/30, raw vectors:

| | Layer 0 (pilot) | Layer 10 | Layer 20 | Layer 30 |
|---|---:|---:|---:|---:|
| `small→large` | 0.125 | -0.017 | 0.084 | 0.016 |
| `cold→hot` | 0.181 | 0.015 | 0.019 | 0.013 |
| averaged / random | 0.016 / 0.012 | 0.019 / 0.005 | -0.004 / -0.012 | 0.012 / 0.044 |

This extends the paper's existing point-stability collapse (3,700-definition sweep) to the
direction claim. Layer-20 `small→large` is above baseline but its sibling direction is not and
the random control at layer 30 also exceeds baseline, so do not present it as a signal.

## 3. Add: mechanistic diagnosis of why depth fails (most novel content)

The paper says the collapse "does not show that later layers erase meaning" and attributes it
to out-of-distribution raw vectors. The new diagnostics make this concrete:

- **Scale mismatch.** Residual norm at the placeholder is 1.7 (embedding), 55 (block 10),
  110 (block 20), 584 (block 30). The injected vectors have norm about 1.5.
- **Causal irrelevance at depth.** At block 30, injecting a zero vector, two different
  anchors, 100x an anchor, or the placeholder's own original residual all produce the
  identical output. The patched position no longer controls the answer, because other
  positions already attended to `X` in blocks 0-29.
- **Additive injection does not rescue it.** Adding `s*V` with norm 3x the residual still
  gives "X" for 100% of outputs at block 30 (62% at block 20, 98% at block 10), and the
  random control equals the lexical directions at block 20 (0.145 vs 0.148).

Conclusion worth stating: with the placeholder mid-prompt, single-position injection cannot
steer the output at depth, whether replacing or adding. This is a property of the readout
design, and it is a methodological warning for any placeholder-style (SelfIE/Patchscope-like)
work. It also motivates a prompt where the patched token is the final position.

Suggested placement: extend Section 5 ("Raw input-space meaning collapses...") with one
paragraph and a small norm table; rewrite the "Scale and depth" Discussion paragraph to
cite the evidence instead of the speculation; shorten the Limitations item on norm matching.

## 4. Suggested abstract and discussion sentences

Abstract: "Direction consistency replicates across five target prompts, but does not
survive injection at residual depths 10, 20 or 30; there, the patched position no longer
controls the output, even under additive injection scaled to the residual norm."

Discussion: "Depth failure is not only a distribution-shift issue: at block 30 the output is
invariant to the injected vector (zero, anchor, or original activation give identical
text), so a mid-prompt placeholder cannot be used as a readout beyond early layers."

## 5. Disclose in Reproducibility / Limitations

- Layer runs use batched generation (60 sequences per call, one RNG stream per batch), so
  text is not seed-for-seed comparable to the pilot's one-at-a-time sampling.
- The additive scale (3x residual norm) was chosen after a small sensitivity check on a
  handful of the same vectors (at 0.25x and 1x outputs did not change). It is not a tuned
  optimum, and other scales were not swept.
- Diagnostics (norms, zero/anchor/original comparison) use one prompt and greedy decoding.
- Layer runs: one model, one prompt, one seed, single prompt family only.
- No Bonferroni or multiplicity correction across 4 directions x 3 layers; read single
  nominal exceedances (layer-20 `small→large`, layer-30 random) as noise-level.

## 6. What not to claim

- Not that deeper layers cannot encode direction-like semantics, only that this readout
  cannot test it.
- Not that the layer-20 `small→large` value is a finding.
- Not that the layer-31 retrieval spike is real (still unreplicated).

## 7. If you want one more experiment before giving up

A Patchscope-style prompt where the patched token is the last position (so no downstream
position has already read `X`), then repeat the layer-10/20/30 H2 test. If it is also flat,
the negative result becomes much stronger. If it shows a signal, it becomes the paper's
headline depth result. Cost is small now (about 2 minutes per layer with batching).
