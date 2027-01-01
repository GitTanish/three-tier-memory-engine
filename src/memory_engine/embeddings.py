"""Deterministic text embeddings for local recall.

The embedder is pluggable. The hashing implementation gives the retrieval
pipeline a dense signal without a model download or a remote dependency.
"""

import hashlib
import math
import re
from typing import Any, Protocol

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
DEFAULT_EMBEDDER_MODEL = "BAAI/bge-small-en-v1.5"
# Raised from 0.63 after single-word "kubernetes" scored 0.646 against an
# unrelated PostgreSQL memory (see test.md calibration record).
DEFAULT_MIN_COSINE = 0.66
_MODEL_CACHE: dict[str, Any] = {}


class SentenceTransformerEmbedder:
    """Local sentence-transformers model behind the Embedder protocol.

    Models load lazily from the local Hugging Face cache (downloaded on first
    use if missing) and are cached per process because loading is expensive.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDER_MODEL,
        min_cosine: float = DEFAULT_MIN_COSINE,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        model = _MODEL_CACHE.get(model_name)
        if model is None:
            model = SentenceTransformer(model_name)
            _MODEL_CACHE[model_name] = model
        self._model = model
        self.id = model_name
        self.min_cosine = min_cosine
        self.dimension = int(model.get_embedding_dimension())

    def embed(self, text: str) -> list[float]:
        vector: list[float] = self._model.encode(
            text, normalize_embeddings=True
        ).tolist()
        return vector


class Embedder(Protocol):
    """Turns text into a fixed-length vector.

    ``min_cosine`` is the abstention floor for dense scores: candidates at or
    below it are excluded from dense ranking. Calibrate per embedder from
    measured gold-vs-unrelated cosine distributions (see evals/).
    """

    id: str
    dimension: int
    min_cosine: float

    def embed(self, text: str) -> list[float]: ...


class HashingEmbedder:
    """Hashing bag-of-words embedder with a stable, process-independent hash.

    shortcut: hashing matches tokens, not meaning; swap in a local model when
    recall quality matters more than zero setup.
    """

    # Dense ranking disabled (floor above max cosine): hashing vectors encode
    # the same tokens BM25 already ranks, so the dense channel only adds
    # collision false positives (measured in evals/report_embedders.json).
    min_cosine = 2.0

    def __init__(self, dimension: int = 256) -> None:
        if dimension < 1:
            raise ValueError("dimension must be at least 1")
        self.dimension = dimension
        # v2: vectors now embed search_text (content+summary+tags); the id bump
        # makes stored v1 vectors rebuild lazily on next recall.
        self.id = f"hashing-v2:{dimension}"

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for token in _TOKEN_RE.findall(text.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest, "big") % self.dimension
            vector[index] += 1.0

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]
