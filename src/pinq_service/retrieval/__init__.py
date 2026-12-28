"""Dense and hybrid retrieval for hosted collections (opt-in per collection; BM25 is the default).

- `embedder`: the `Embedder` protocol (L2-normalised float32 vectors) and its backends:
  `FastEmbedEmbedder` (local ONNX, the optional `hybrid` extra, imported only when one is
  constructed), `LiteLLMEmbedder` (any provider litellm reaches), `HashingEmbedder` (a
  deterministic fake for tests).
- `dense`: `DenseIndex`, exact brute-force cosine over a collection's units, and its
  self-describing file format (no pickle).
- `fusion`: `rrf`, reciprocal-rank fusion of uid rankings.
- `hybrid`: `HybridRetriever`, BM25 and dense fused by `rrf`, a `pinq.protocols.Retriever`.

Importing this package imports neither fastembed nor litellm.
"""
