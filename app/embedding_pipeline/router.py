"""Endpoints del pipeline de embeddings y del almacén vectorial.

POST /embeddings/ingest: un presupuesto -> chunks estructurales -> embeddings -> Postgres.

    duplicado? -> chunker.chunk -> embedder.embed_many (un lote) -> documents + chunks -> commit

- 200: el id del documento, cuántos chunks se han creado, la dimensión y el tiempo.
- 409: ya hay un documento con ese source_path (se devuelve su id).
- 422: el JSON no cumple el esquema (validadores de schemas.py).
- 503: falta OPENAI_API_KEY o DATABASE_URL.
- 500: la API de embeddings ha fallado. Al cliente, un mensaje genérico; el detalle, al log.

Los embeddings se calculan antes de insertar nada: si OpenAI falla, no queda un documento
huérfano sin chunks. El documento y sus chunks se insertan en una sola transacción.

POST /search: embebe la consulta con el mismo modelo y devuelve los k chunks más cercanos
por distancia coseno (sequential scan: todavía no hay índice vectorial).
Session 10: hybrid mode (vector + full-text, RRF) and cross-encoder reranking, switchable per
request or by configuration (retrieval/pipeline.py).

POST /embeddings/compare: varias estrategias de chunking sobre los mismos presupuestos, con
sus estadísticas y el top-k de cada una para unas consultas (ver comparison.py). Es síncrono
(`def`): FastAPI lo ejecuta en su pool de hilos. En los endpoints async, las llamadas al SDK
síncrono de OpenAI van a un hilo (run_in_threadpool) para no bloquear el bucle de eventos.
"""

import time
from typing import Annotated

import openai
import structlog
from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.embedding_pipeline import store
from app.embedding_pipeline.chunker import ChunkingError, JSONStructuralChunker
from app.embedding_pipeline.comparison import ChunkingComparator
from app.embedding_pipeline.db import get_session
from app.embedding_pipeline.embedder import (
    EmbeddingsNotConfigured,
    OpenAIEmbedder,
    estimate_cost_usd,
)
from app.embedding_pipeline.retrieval import Reranker, RerankerUnavailable, get_reranker, retrieve
from app.embedding_pipeline.schemas import (
    CompareRequest,
    CompareResponse,
    IngestRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
)
from app.embedding_pipeline.strategies import build_chunker

log = structlog.get_logger(module=__name__)

router = APIRouter(prefix="/embeddings", tags=["embeddings"])
search_router = APIRouter(tags=["search"])

CHUNK_TYPE = "budget_component"
EMBEDDINGS_FAILED = "No se han podido generar los embeddings"


def get_embedder() -> OpenAIEmbedder:
    try:
        return OpenAIEmbedder()
    except EmbeddingsNotConfigured as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


ERROR_RESPONSES = {
    500: {"description": "Error de la API de OpenAI"},
    503: {"description": "Falta OPENAI_API_KEY (o DATABASE_URL en el almacén vectorial)"},
}
Embedder = Annotated[OpenAIEmbedder, Depends(get_embedder)]
Session = Annotated[AsyncSession, Depends(get_session)]


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _already_ingested(document_id: int) -> JSONResponse:
    return JSONResponse(
        status_code=409, content={"detail": "Document already ingested", "document_id": document_id}
    )


@router.post(
    "/ingest",
    response_model=IngestResponse,
    responses={**ERROR_RESPONSES, 409: {"description": "Documento ya ingerido"}},
)
async def ingest(request: IngestRequest, embedder: Embedder, session: Session):
    started = time.perf_counter()
    existing = await store.find_document_id(session, request.source_path)
    if existing is not None:
        return _already_ingested(existing)

    budget = request.content
    chunks = JSONStructuralChunker().chunk([budget])
    try:
        embedded = await run_in_threadpool(embedder.embed_many, chunks)
    except openai.OpenAIError as e:
        log.error("embedding_ingest_failed", error_type=type(e).__name__, error=str(e))
        raise HTTPException(status_code=500, detail=EMBEDDINGS_FAILED) from e

    metadata = {
        "budget_id": budget.budget_id,
        "client": budget.client_metadata.model_dump(),
        "project_summary": budget.project_summary,
        "main_technology": budget.main_technology,
        "year": budget.year,
        "total_estimated_hours": budget.total_estimated_hours,
    }
    try:
        document_id = await store.save_document(
            session,
            source_path=request.source_path,
            document_type=request.document_type,
            metadata=metadata,
            chunk_type=CHUNK_TYPE,
            chunks=embedded,
        )
    except IntegrityError:
        # Otra petición ha ingerido el mismo source_path a la vez (índice único)
        await session.rollback()
        return _already_ingested(await store.find_document_id(session, request.source_path))

    tokens = sum(c.token_count for c in chunks)
    response = IngestResponse(
        document_id=document_id,
        chunks_created=len(embedded),
        embedding_dimension=len(embedded[0].embedding),
        ingestion_time_ms=_elapsed_ms(started),
    )
    log.info(
        "embedding_ingest_completed",
        source_path=request.source_path,
        tokens=tokens,
        estimated_cost_usd=estimate_cost_usd(tokens),
        **response.model_dump(),
    )
    return response


@search_router.post("/search", response_model=SearchResponse, responses=ERROR_RESPONSES)
async def search(
    request: SearchRequest,
    embedder: Embedder,
    session: Session,
    reranker: Annotated[Reranker, Depends(get_reranker)],
) -> SearchResponse:
    """The k best chunks for the query.

    mode and rerank default to SEARCH_MODE and RERANK_ENABLED, so the four configurations
    (vector or hybrid, with or without reranking) can be switched per request or by
    configuration, without touching code. 503 if reranking is requested but its optional
    dependencies are not installed.
    """
    settings = get_settings()
    mode = request.mode or settings.search_mode
    rerank = settings.rerank_enabled if request.rerank is None else request.rerank
    started = time.perf_counter()
    try:
        query_vector = await run_in_threadpool(embedder.embed_one, request.query)
    except openai.OpenAIError as e:
        log.error("search_failed", error_type=type(e).__name__, error=str(e))
        raise HTTPException(status_code=500, detail=EMBEDDINGS_FAILED) from e
    try:
        result = await retrieve(
            session,
            query=request.query,
            query_vector=query_vector,
            k=request.k,
            mode=mode,
            rerank=rerank,
            recall_k=settings.search_recall_k,
            rrf_k=settings.rrf_k,
            reranker=reranker,
        )
    except RerankerUnavailable as e:
        log.error("search_failed", error_type=type(e).__name__, error=str(e))
        raise HTTPException(status_code=503, detail=str(e)) from e
    response = SearchResponse(
        query=request.query,
        k=request.k,
        mode=mode,
        rerank=rerank,
        search_time_ms=_elapsed_ms(started),
        timings_ms=result.timings_ms,
        results=[
            SearchResult(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                chunk_type=chunk.chunk_type,
                content=chunk.content,
                distance=chunk.distance,
                metadata=chunk.meta,
                keyword_rank=chunk.keyword_rank,
                rrf_score=chunk.rrf_score,
                rerank_score=chunk.rerank_score,
            )
            for chunk in result.chunks
        ],
    )
    log.info(
        "search_completed",
        k=request.k,
        mode=mode,
        rerank=rerank,
        results=len(response.results),
        search_time_ms=response.search_time_ms,
        best_distance=response.results[0].distance if response.results else None,
    )
    return response


@router.post("/compare", response_model=CompareResponse, responses=ERROR_RESPONSES)
def compare(
    request: CompareRequest, embedder: Annotated[OpenAIEmbedder, Depends(get_embedder)]
) -> CompareResponse:
    """Compara estrategias de chunking: estadísticas del corpus y top-k por consulta.

    Por defecto, solo las estrategias que no llaman a ninguna API al trocear. semantic,
    propositional y contextual_retrieval cuestan dinero y pueden tardar minutos.
    """
    chunkers = [build_chunker(name, embedder) for name in request.strategies]
    try:
        response = ChunkingComparator(chunkers, embedder).run(
            request.budgets, request.queries, request.top_k
        )
    except (openai.OpenAIError, ChunkingError) as e:
        log.error("chunking_compare_failed", error_type=type(e).__name__, error=str(e))
        raise HTTPException(
            status_code=500, detail="No se ha podido completar la comparación"
        ) from e
    log.info(
        "chunking_compare_completed",
        strategies=request.strategies,
        queries=len(request.queries),
        chunks={s.strategy: s.chunks for s in response.stats},
    )
    return response
