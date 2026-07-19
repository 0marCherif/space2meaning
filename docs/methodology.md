# Methodology

Let `M` be a frozen decoder-only model with input embedding dimension `d`. For
an explanation prompt containing a unique placeholder token `X`, replace its
lookup embedding by a constructed vector `p` before the first Transformer
layer. Sampling from `M` produces a description `D(p, seed)`.

The executable primary subject is Qwen3 8B, a public instruction-tuned model
with a standard input embedding path. Gemma 3 12B IT is architecturally
suitable but its gated weights were not accessible from the experiment host.
Gemma 4 was tested first but rejected for the main experiment because its
Per-Layer Embeddings separately inject discrete token identity throughout the
network. With Gemma 4, replacing the initial lookup alone is therefore not
equivalent to replacing the complete input representation.

## Point stability

For each point `p_i`, generate repeated descriptions and encode them with a
sentence encoder `E`:

`z_i,r = E(D(p_i, seed_r))`.

Point stability is the mean pairwise cosine similarity among `z_i,r` for the
same point. The primary comparison is the distribution of intra-point
similarities against similarities between different points.

Points are sampled as calibrated random-sphere vectors, diagonal empirical
Gaussians, token interpolations, and a small number of extrapolations. Real
token embeddings are sanity checks, not the primary evidence.

## Parallel trajectories

For anchor `p_i`, unit direction `u`, step scale `s`, and amplitude `alpha`,
construct:

`p_i(alpha) = p_i + alpha * s * u`.

Average sentence embeddings over repeated generations at each trajectory
position:

`z_i,alpha = mean_r E(D(p_i(alpha), seed_r))`.

Define adjacent semantic displacements:

`delta_i,alpha = z_i,alpha+step - z_i,alpha`.

Direction consistency is the mean pairwise cosine similarity between
`delta_i,alpha` from different anchors for a fixed direction and step. The
minimal baseline compares these values with similarities between displacements
created by different directions.

## Natural-language direction report

For each trajectory, the subject model receives the ordered descriptions but
not the numerical vectors. It reports:

1. what changes progressively;
2. what remains invariant;
3. a concise characterization of the transformation;
4. whether no coherent trend is visible.

Report embeddings are compared within and across directions. A final synthesis
uses all per-anchor reports for one direction.

## Interpretation limits

Repeated descriptions demonstrate behavioral stability under this decoding
procedure. They do not by themselves establish that a generated explanation is
a causally faithful account of the model's internal computation. Likewise, the
experiments sample finite regions and do not prove that every vector has a
meaning.
