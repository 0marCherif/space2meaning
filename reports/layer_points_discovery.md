# What we discovered today

We injected 100 arbitrary continuous points into Qwen3-8B at the embedding
output and before each of its 36 transformer blocks, producing 3,700
deterministic definitions.

At the input and first-block boundary, the model preserves point identity
perfectly. From the next boundary onward, definitions of the same point are no
more similar than definitions of different points: the semantic cosine gap
falls from 0.463 to approximately zero.

This means an input-embedding point cannot simply be moved unchanged into a
later residual stream and retain its meaning. The unusual retrieval spike at
layer 31 may reflect a weak hidden identity signal, but it needs replication
before being treated as a real finding.
