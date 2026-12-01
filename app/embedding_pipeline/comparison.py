"""Comparación de estrategias de chunking sobre el mismo corpus.

Dos señales informales (las métricas formales, recall@k o NDCG, llegan con las evals de
recuperación):

1. Estadísticas del corpus por estrategia: cuántos chunks, cómo se reparten los tokens
   (mínimo, p50, p95, máximo) y cuántos son degenerados: huérfanos (menos de
   ORPHAN_MAX_TOKENS, sin contenido suficiente para significar algo) u obesos (más de
   OBESE_MIN_TOKENS, mezclan tantas cosas que su vector no representa ninguna). Además, lo
   que cuesta trocear (llamadas extra a la API) y embeber.
2. Top-k por coseno para un conjunto fijo de consultas: los chunks que recupera cada
   estrategia, con su similitud, para juzgarlos a ojo.

Todo en memoria: no se persiste nada (los vectores en base de datos son la sesión 8). Cada
estrategia trocea una sola vez y embebe sus chunks una sola vez, aunque haya varias
consultas.
"""

import time
from collections.abc import Callable

from app.embedding_pipeline.chunker import Chunker
from app.embedding_pipeline.embedder import OpenAIEmbedder, cosine_similarity, estimate_cost_usd
from app.embedding_pipeline.schemas import (
    Budget,
    CompareResponse,
    EmbeddedChunk,
    QueryResult,
    StrategyStats,
    TopChunk,
)
from app.embedding_pipeline.strategies.text import percentile

ORPHAN_MAX_TOKENS = 20
OBESE_MIN_TOKENS = 800
PREVIEW_CHARS = 160


def preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def top_k(query_vector: list[float], embedded: list[EmbeddedChunk], k: int) -> list[TopChunk]:
    scored = sorted(
        ((cosine_similarity(query_vector, c.embedding), c) for c in embedded),
        key=lambda pair: pair[0],
        reverse=True,
    )
    return [
        TopChunk(chunk_id=c.chunk_id, similarity=round(score, 4), preview=preview(c.text))
        for score, c in scored[:k]
    ]


class ChunkingComparator:
    def __init__(
        self,
        chunkers: list[Chunker],
        embedder: OpenAIEmbedder,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.chunkers = chunkers
        self.embedder = embedder
        self.clock = clock

    def run(self, budgets: list[Budget], queries: list[str], k: int = 3) -> CompareResponse:
        query_vectors = self.embedder.embed_texts(queries) if queries else []
        stats, results = [], []
        for chunker in self.chunkers:
            started = self.clock()
            chunks = chunker.chunk(budgets)
            seconds = self.clock() - started
            embedded = self.embedder.embed_many(chunks)
            tokens = [c.token_count for c in chunks] or [0]
            stats.append(
                StrategyStats(
                    strategy=chunker.name,
                    chunks=len(chunks),
                    tokens_min=min(tokens),
                    tokens_p50=round(percentile(tokens, 50), 1),
                    tokens_p95=round(percentile(tokens, 95), 1),
                    tokens_max=max(tokens),
                    orphan_chunks=sum(t < ORPHAN_MAX_TOKENS for t in tokens),
                    obese_chunks=sum(t > OBESE_MIN_TOKENS for t in tokens),
                    ingestion_api_calls=chunker.last_extra_api_calls,
                    ingestion_cost_usd=round(chunker.last_extra_cost_usd, 6),
                    embedding_cost_usd=estimate_cost_usd(sum(tokens)),
                    chunking_seconds=round(seconds, 2),
                )
            )
            results += [
                QueryResult(query=query, strategy=chunker.name, top=top_k(vector, embedded, k))
                for query, vector in zip(queries, query_vectors, strict=True)
            ]
        return CompareResponse(stats=stats, results=results)


def to_markdown(response: CompareResponse) -> str:
    """El informe de la comparación en Markdown (scripts/compare_chunkers.py --output)."""
    lines = [
        "| Estrategia | Chunks | Mín | p50 | p95 | Máx | Huérfanos (<20) | Obesos (>800) "
        "| Llamadas al trocear | Coste al trocear ($) | Coste de embeber ($) | Segundos |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in response.stats:
        lines.append(
            f"| {s.strategy} | {s.chunks} | {s.tokens_min} | {s.tokens_p50} | {s.tokens_p95} "
            f"| {s.tokens_max} | {s.orphan_chunks} | {s.obese_chunks} | {s.ingestion_api_calls} "
            f"| {s.ingestion_cost_usd:.6f} | {s.embedding_cost_usd:.6f} | {s.chunking_seconds} |"
        )
    for query in dict.fromkeys(r.query for r in response.results):
        lines += ["", f"### {query}", ""]
        for result in (r for r in response.results if r.query == query):
            hits = " · ".join(f"`{t.chunk_id}` ({t.similarity:.3f})" for t in result.top)
            lines.append(f"- **{result.strategy}**: {hits}")
    return "\n".join(lines) + "\n"
