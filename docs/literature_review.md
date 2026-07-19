# Literature review

## Closest precedents

### SelfIE

Chen, Vondrick, and Mao, *SelfIE: Self-Interpretation of Large Language Model
Embeddings* (ICML 2024), extracts a hidden representation from a source forward
pass and injects it into an interpretation prompt processed by the same model.
Autoregressive generation verbalizes information recoverable from the patched
representation. This is the closest peer-reviewed precedent for our injection
and explanation mechanism.

- Paper: https://proceedings.mlr.press/v235/chen24ao.html
- Shared mechanism: a placeholder representation is replaced and the frozen
  model completes an explanation-seeking prompt.
- Difference: SelfIE focuses on interpreting observed hidden states and model
  reasoning. We study sampled input-space points and repeated parallel
  trajectories to characterize a displacement operator.

### Patchscopes

Ghandeharioun et al., *Patchscopes: A Unifying Framework for Inspecting Hidden
Representations of Language Models* (ICML 2024), formalizes representation
inspection as patching a source state into a target prompt, layer, position, and
possibly model. It subsumes several lenses and permits expressive natural
language decoding.

- Paper: https://proceedings.mlr.press/v235/ghandeharioun24a.html
- Relevance: Space-to-Meaning is naturally expressible as a layer-0
  Patchscope whose source is a constructed rather than observed vector.
- Difference: our unit of analysis is a common displacement across trajectories,
  not information in one contextual hidden state.

### Self-explaining SAE features

Kharlapenko et al., *Self-explaining SAE features* (2024), asks variants of
“What is the meaning of the word X?”, replaces the representation at `X` with a
sparse-autoencoder decoder direction, and generates an explanation. It reports
that layer 0 works, but that scale is a sensitive hyperparameter: low scales can
produce contradictory explanations and high scales generic ones.

- Report: https://www.alignmentforum.org/posts/8ev6coxChSWcxCDy8/self-explaining-sae-features
- Importance: this is almost exactly the prompt and intervention considered
  here, and motivates explicit scale calibration and repeated sampling.
- Difference: it evaluates labeled SAE directions individually against
  auto-interpretability labels. We infer the effect of a direction from changes
  across many anchors and steps.

### InSPEcT

Ramati et al., *Eliciting Textual Descriptions from Representations of
Continuous Prompts* (Findings of ACL 2025), applies a task-description
Patchscope to learned soft prompts and elicits task and bias descriptions.

- Paper: https://aclanthology.org/2025.findings-acl.849/
- Similarity: natural-language descriptions are not restricted to nearest
  vocabulary tokens and the inputs can be off the natural token manifold.
- Difference: InSPEcT interprets multi-token prompts optimized for known
  classification tasks, whereas this study samples individual points and
  studies geometric translations.

### Vocab Diet

*Vocab Diet: Reshaping the Vocabulary of LLMs with Vector Arithmetic* (2025)
constructs morphological transformations such as `walked = walk + past tense`
in input and output embedding spaces, then uses Patchscopes to inspect whether
composed inputs resolve to intended forms.

- Preprint: https://arxiv.org/abs/2510.17001
- Importance: it directly establishes that additive input-embedding offsets can
  be processed meaningfully by pretrained LLMs.
- Difference: its transformations are supervised by morphology and evaluated
  for vocabulary compression. We test whether a direction's effect can be
  inferred from textual trajectories, including random directions and anchors.

## Related vector-to-text methods

- Morris et al., *Text Embeddings Reveal (Almost) As Much As Text* (EMNLP
  2023), trains Vec2Text to reconstruct source text from dense encoder
  embeddings. It is embedding inversion with a trained decoder rather than
  native interpretation through a replaced input token.
- Li et al., *Demystifying Embedding Spaces Using Large Language Models* (ICLR
  2024), trains adapters and an Embedding Language Model to converse about
  external domain embeddings.
- Activation Oracles (2025) fine-tune models to accept activations as an input
  modality and answer arbitrary questions about them.
- Natural Language Autoencoders (2026) jointly train an activation verbalizer
  and reconstructor through a natural-language bottleneck.
- *Learning Self-Interpretation from Interpretability Artifacts* (2026) trains
  lightweight adapters on vector-label pairs and shows that untrained SelfIE is
  highly scale-sensitive.

## Representation directions

Representation Engineering and the Linear Representation Hypothesis motivate
the use of additive concept directions. Most of this literature operates in the
residual stream at selected internal layers. Input token embeddings are a
different object: their vectors are static vocabulary parameters before
contextualization. Results about residual-stream steering therefore do not
transfer automatically to the input space.

Sparse-autoencoder decoder vectors are likewise defined in the activation space
of the layer on which the SAE was trained. Although their dimension may match
the input embedding dimension, injecting one at layer 0 is a cross-layer
decoding experiment that generally needs scale matching or an adapter.

## Model-architecture caveat discovered in the pilot

Gemma 4 uses Per-Layer Embeddings (PLE): besides the main token lookup vector,
the model retrieves another token-identity representation and combines it into
every Transformer layer. A direct pilot showed that replacing `X` by the exact
main embedding of `small` did not reproduce the interpretation of `small`.
Consequently, Gemma 4 does not isolate the intervention proposed here unless
one also defines how an arbitrary point maps into all PLE tables. The main
experiment therefore uses a standard embedding-only architecture. Gemma 3 12B
IT was the preferred replacement but was gated on the experiment host, so the
executable pilot uses public Qwen3 8B. The Gemma 4 failure is retained as a
methodological result rather than hidden by a model substitution.

## Proposed contribution

Space-to-Meaning does not claim the vector-to-text prompting operation as new.
It asks a different question:

> Given descriptions generated at `p_i + alpha d` for several independent
> anchors `p_i`, can the shared semantic effect of `d` be recovered in natural
> language and quantified across trajectories?

The proposed evidence combines stochastic point stability, semantic deltas
between adjacent trajectory positions, and natural-language transformation
reports. Causal faithfulness and exhaustive coverage of the embedding space are
outside the first study.
