# -*- coding: utf-8 -*-
"""
src/ingestion/embedder.py

Embedding generation, behind a provider interface.

Two reasons for the indirection:
  - The embedding model is a versioned config value (see
    config/versions/cfg_*.yaml). Swapping it must not mean rewriting the
    ingestion pipeline, and every eval run records which one produced the
    index.
  - Tests and CI need to run the full pipeline without downloading a
    model. HashEmbedProvider gives deterministic vectors offline.

Caching is by chunk content hash. Contract boilerplate repeats heavily
across a portfolio, so the same clause text should be embedded once
regardless of how many documents contain it.
"""

from __future__ import annotations

import hashlib
import struct
from typing import Iterable, Optional, Protocol, runtime_checkable

from config.settings import settings
from logger.custom_logger import CustomLogger
from src.core.models import Chunk

logger = CustomLogger().get_logger(__name__)


class SparseVector:
    """Sparse vector as parallel index/value arrays, matching Qdrant's shape."""

    __slots__ = ("indices", "values")

    def __init__(self, indices: list[int], values: list[float]):
        self.indices = indices
        self.values = values

    def __len__(self) -> int:
        return len(self.indices)


@runtime_checkable
class EmbeddingProvider(Protocol):
    """What the ingestion pipeline needs from an embedding backend."""

    name: str
    dimension: int
    supports_sparse: bool

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


# ------------------------------------------------------------
# Production provider
# ------------------------------------------------------------


class FastEmbedProvider:
    """ONNX-backed dense (and optionally sparse) embeddings.

    fastembed is used rather than sentence-transformers because it needs
    no torch — roughly 50MB instead of 2GB — which matters for worker
    image size. Swap for a torch backend when the reranker arrives in
    Phase 5 and torch is present anyway.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        sparse_model_name: str = "Qdrant/bm25",
        enable_sparse: bool = True,
        batch_size: int = 64,
    ):
        from fastembed import TextEmbedding

        self.name = model_name or settings.embedding_model
        self.batch_size = batch_size

        logger.info("embedder_loading", model=self.name)
        self._dense = TextEmbedding(model_name=self.name)
        self.dimension = self._probe_dimension()

        self._sparse = None
        self.supports_sparse = False
        if enable_sparse:
            try:
                from fastembed import SparseTextEmbedding

                self._sparse = SparseTextEmbedding(model_name=sparse_model_name)
                self.supports_sparse = True
                logger.info("sparse_embedder_loaded", model=sparse_model_name)
            except Exception as exc:
                # Sparse is a Phase 5 quality feature; dense-only is a valid
                # degraded mode, not a failure.
                logger.warning("sparse_embedder_unavailable", error=str(exc))

        logger.info(
            "embedder_ready",
            model=self.name,
            dimension=self.dimension,
            sparse=self.supports_sparse,
        )

    def _probe_dimension(self) -> int:
        return len(next(iter(self._dense.embed(["dimension probe"]))))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._dense.embed(texts, batch_size=self.batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._dense.query_embed(text))).tolist()

    def embed_documents_sparse(self, texts: list[str]) -> list[SparseVector]:
        if not self.supports_sparse:
            return []
        return [
            SparseVector(v.indices.tolist(), v.values.tolist())
            for v in self._sparse.embed(texts, batch_size=self.batch_size)
        ]

    def embed_query_sparse(self, text: str) -> Optional[SparseVector]:
        if not self.supports_sparse:
            return None
        v = next(iter(self._sparse.query_embed(text)))
        return SparseVector(v.indices.tolist(), v.values.tolist())


# ------------------------------------------------------------
# Offline provider
# ------------------------------------------------------------


class HashEmbedProvider:
    """Deterministic pseudo-embeddings from a content hash.

    NOT semantically meaningful — identical text yields identical vectors
    and nothing else. Exists so the ingestion and retrieval pipeline can
    be tested end to end without a model download, in CI or offline.
    """

    def __init__(self, dimension: int = 384, enable_sparse: bool = True):
        self.name = "hash-stub"
        self.dimension = dimension
        self.supports_sparse = enable_sparse

    def _vector(self, text: str) -> list[float]:
        out: list[float] = []
        counter = 0
        while len(out) < self.dimension:
            digest = hashlib.sha256(f"{text}:{counter}".encode()).digest()
            for i in range(0, len(digest) - 3, 4):
                if len(out) >= self.dimension:
                    break
                (raw,) = struct.unpack("I", digest[i : i + 4])
                out.append((raw / 2**32) * 2 - 1)
            counter += 1

        norm = sum(x * x for x in out) ** 0.5 or 1.0
        return [x / norm for x in out]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)

    def _sparse_vector(self, text: str) -> SparseVector:
        """Token-frequency sparse vector — a crude but real BM25 stand-in."""
        counts: dict[int, float] = {}
        for token in text.lower().split():
            token_id = int(hashlib.md5(token.encode()).hexdigest()[:8], 16) % 100_000
            counts[token_id] = counts.get(token_id, 0.0) + 1.0
        items = sorted(counts.items())
        return SparseVector([i for i, _ in items], [v for _, v in items])

    def embed_documents_sparse(self, texts: list[str]) -> list[SparseVector]:
        return [self._sparse_vector(t) for t in texts] if self.supports_sparse else []

    def embed_query_sparse(self, text: str) -> Optional[SparseVector]:
        return self._sparse_vector(text) if self.supports_sparse else None


# ------------------------------------------------------------
# Caching wrapper
# ------------------------------------------------------------


class CachedEmbedder:
    """Wraps a provider with a content-hash cache.

    In-process dict for now. Phase 3 moves this to Redis so the cache is
    shared across workers, at which point repeated boilerplate across a
    whole portfolio is embedded once globally rather than once per worker.
    """

    def __init__(self, provider: EmbeddingProvider):
        self.provider = provider
        self._dense_cache: dict[str, list[float]] = {}
        self._sparse_cache: dict[str, SparseVector] = {}
        self.hits = 0
        self.misses = 0

    @property
    def name(self) -> str:
        return self.provider.name

    @property
    def dimension(self) -> int:
        return self.provider.dimension

    @property
    def supports_sparse(self) -> bool:
        return getattr(self.provider, "supports_sparse", False)

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def embed_chunks(
        self, chunks: list[Chunk]
    ) -> tuple[list[list[float]], list[Optional[SparseVector]]]:
        """Embed chunks, computing vectors only for cache misses."""
        keys = [self._key(c.text) for c in chunks]

        pending_idx = [i for i, k in enumerate(keys) if k not in self._dense_cache]
        self.hits += len(chunks) - len(pending_idx)
        self.misses += len(pending_idx)

        if pending_idx:
            texts = [chunks[i].text for i in pending_idx]

            for i, vector in zip(pending_idx, self.provider.embed_documents(texts)):
                self._dense_cache[keys[i]] = vector

            if self.supports_sparse:
                sparse_vectors = self.provider.embed_documents_sparse(texts)
                for i, vector in zip(pending_idx, sparse_vectors):
                    self._sparse_cache[keys[i]] = vector

        dense = [self._dense_cache[k] for k in keys]
        sparse = [self._sparse_cache.get(k) for k in keys]
        return dense, sparse

    def embed_query(self, text: str) -> list[float]:
        return self.provider.embed_query(text)

    def embed_query_sparse(self, text: str) -> Optional[SparseVector]:
        fn = getattr(self.provider, "embed_query_sparse", None)
        return fn(text) if fn else None

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


def build_embedder(
    provider: Optional[EmbeddingProvider] = None, offline: bool = False
) -> CachedEmbedder:
    """Construct the configured embedder, falling back to the stub offline."""
    if provider is not None:
        return CachedEmbedder(provider)

    if offline:
        return CachedEmbedder(HashEmbedProvider())

    try:
        return CachedEmbedder(FastEmbedProvider())
    except Exception as exc:
        logger.warning(
            "fastembed_unavailable_using_stub",
            error=str(exc),
            note="vectors will NOT be semantically meaningful",
        )
        return CachedEmbedder(HashEmbedProvider())
