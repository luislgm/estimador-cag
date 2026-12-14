"""Retrieval pipeline: vector or hybrid recall, optional cross-encoder rerank (session 10).

The four configurations of the exercise come from two independent switches:

    mode="vector"  rerank=False   A  cosine k-NN, top-k (the session 8 baseline)
    mode="hybrid"  rerank=False   B  vector + keyword branches fused with RRF, top-k
    mode="vector"  rerank=True    C  cosine top-recall_k, cross-encoder, top-k
    mode="hybrid"  rerank=True    D  RRF over both branches, top-recall_k, cross-encoder, top-k

Without reranking, configuration A asks the database for exactly k rows, as /search always
did. Any other configuration recalls recall_k candidates per branch (50 by default), because
fusion and reranking can only promote what was recalled: the wider the recall, the more
chances to fix the vector ranking, and the more pairs the cross-encoder has to score.

The query vector is computed by the caller (the endpoint embeds once and the evaluation
script reuses it across configurations), so the timings here cover retrieval only:
database branches, fusion and reranking.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.embedding_pipeline import store
from app.embedding_pipeline.retrieval.fusion import reciprocal_rank_fusion
from app.embedding_pipeline.retrieval.reranker import Reranker

log = structlog.get_logger(module=__name__)

SearchMode = Literal["vector", "hybrid"]


@dataclass
class RetrievedChunk:
    id: int
    document_id: int
    chunk_type: str
    content: str
    meta: dict[str, Any]
    # Each signal is None when the chunk did not go through that stage (a chunk recalled only
    # by the keyword branch has no distance; nothing has an rrf_score in vector mode)
    distance: float | None = None
    keyword_rank: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    mode: SearchMode
    rerank: bool
    candidates: int  # how many chunks reached the final cut (or the reranker)
    timings_ms: dict[str, float] = field(default_factory=dict)


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


def _from_row(row: Any) -> RetrievedChunk:
    return RetrievedChunk(
        id=row.id,
        document_id=row.document_id,
        chunk_type=row.chunk_type,
        content=row.content,
        meta=row.meta,
    )


async def retrieve(
    session: AsyncSession,
    *,
    query: str,
    query_vector: list[float],
    k: int,
    mode: SearchMode,
    rerank: bool,
    recall_k: int,
    rrf_k: int,
    reranker: Reranker | None = None,
) -> RetrievalResult:
    """The k best chunks for the query under the given configuration."""
    if rerank and reranker is None:
        raise ValueError("rerank=True needs a reranker")
    started = time.perf_counter()
    timings: dict[str, float] = {}
    # Configuration A keeps the original behaviour: ask the database for k rows only
    depth = k if (mode == "vector" and not rerank) else max(k, recall_k)

    step = time.perf_counter()
    vector_rows = await store.nearest_chunks(session, query_vector, depth)
    timings["vector_ms"] = _elapsed_ms(step)
    by_id: dict[int, RetrievedChunk] = {}
    for row in vector_rows:
        by_id[row.id] = _from_row(row)
        by_id[row.id].distance = round(row.distance, 6)

    if mode == "hybrid":
        step = time.perf_counter()
        keyword_rows = await store.keyword_chunks(session, query, depth)
        timings["keyword_ms"] = _elapsed_ms(step)
        for row in keyword_rows:
            chunk = by_id.setdefault(row.id, _from_row(row))
            chunk.keyword_rank = round(row.rank, 6)
        fused = reciprocal_rank_fusion(
            [[row.id for row in vector_rows], [row.id for row in keyword_rows]], k=rrf_k
        )
        candidates = []
        for chunk_id, score in fused[:depth]:
            by_id[chunk_id].rrf_score = round(score, 6)
            candidates.append(by_id[chunk_id])
    else:
        candidates = [by_id[row.id] for row in vector_rows]

    if rerank:
        step = time.perf_counter()
        # CPU-bound model inference: off the event loop
        scores = await asyncio.to_thread(
            reranker.score, query, [chunk.content for chunk in candidates]
        )
        timings["rerank_ms"] = _elapsed_ms(step)
        for chunk, score in zip(candidates, scores, strict=True):
            chunk.rerank_score = round(score, 6)
        # Stable sort: equal scores keep the recall order
        ranked = sorted(candidates, key=lambda chunk: chunk.rerank_score, reverse=True)
    else:
        ranked = candidates

    timings["total_ms"] = _elapsed_ms(started)
    result = RetrievalResult(
        chunks=ranked[:k], mode=mode, rerank=rerank, candidates=len(candidates), timings_ms=timings
    )
    log.info(
        "retrieval_completed",
        mode=mode,
        rerank=rerank,
        k=k,
        candidates=len(candidates),
        results=len(result.chunks),
        **timings,
    )
    return result
