"""Cross-encoder reranker wrapper (session 10).

Adapted from the wrapper shipped in the course repository (branch session_10,
app/generation/rag/retrieval/reranker.py) to this project's settings and layout.

The embedding retriever is a bi-encoder: it encodes the query and each chunk separately, and
relevance is the cosine of two vectors that never saw each other. Fast, but coarse. A
cross-encoder reads the (query, chunk) pair together and outputs one relevance score,
attending across both texts: much more accurate, far too slow for the whole corpus. Hence
recall-then-rerank: the cheap branches recall a wide candidate set, the cross-encoder
rescores only those (pipeline.retrieve decides the widths).

The default model (cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) is multilingual, so Spanish
queries work against the English corpus, and small enough to run on CPU. It loads lazily on
the first rerank: importing this module stays cheap and torch is only needed when reranking
is actually used. sentence-transformers is an optional extra (``uv sync --extra rerank``).
"""

import threading
import time
from functools import lru_cache
from typing import Protocol

import structlog

from app.config import get_settings

log = structlog.get_logger(module=__name__)


class RerankerUnavailable(Exception):
    """The reranker cannot run: the optional dependencies are not installed."""


class Reranker(Protocol):
    """What the pipeline needs from a reranker (lets tests use a fake one)."""

    model_name: str

    def score(self, query: str, documents: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Lazily loaded cross-encoder that scores (query, document) pairs.

    One instance owns one model. Loading is guarded by a lock, so two concurrent first
    reranks do not download or load the model twice.
    """

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None  # sentence_transformers.CrossEncoder, loaded on demand
        self._load_lock = threading.Lock()

    def load(self) -> None:
        """Load the model now (verify script and warm-up)."""
        self._ensure_loaded()

    def _ensure_loaded(self):
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is not None:  # another thread loaded it while we waited
                return self._model
            try:
                # Imported here, not at module level: keeps torch out of app startup and tests
                from sentence_transformers import CrossEncoder
            except ImportError as e:
                raise RerankerUnavailable(
                    "reranking needs the optional dependencies: uv sync --extra rerank"
                ) from e
            started = time.perf_counter()
            self._model = CrossEncoder(self.model_name)
            log.info(
                "reranker_loaded",
                model=self.model_name,
                load_ms=int((time.perf_counter() - started) * 1000),
            )
            return self._model

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Relevance of each document for the query, in input order (higher = better).

        One forward pass over all the pairs (sentence-transformers batches internally).
        """
        if not documents:
            return []
        model = self._ensure_loaded()
        started = time.perf_counter()
        scores = model.predict([(query, document) for document in documents])
        log.info(
            "reranker_scored",
            model=self.model_name,
            pairs=len(documents),
            score_ms=int((time.perf_counter() - started) * 1000),
        )
        return [float(score) for score in scores]


@lru_cache
def get_reranker() -> CrossEncoderReranker:
    """The process-wide reranker (one loaded model shared by every request)."""
    return CrossEncoderReranker(get_settings().reranker_model)
