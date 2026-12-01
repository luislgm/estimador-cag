"""POST /embeddings/ingest: presupuestos -> chunks estructurales -> embeddings.

    chunker.chunk(budgets) -> embedder.embed_many(chunks) -> IngestResponse

- 200: los chunks con su embedding y las estadísticas (tokens y coste estimado).
- 422: el JSON no cumple el esquema (lo gestiona FastAPI con los validadores de schemas.py).
- 503: falta OPENAI_API_KEY.
- 500: la API de embeddings ha fallado. Al cliente, un mensaje genérico; el detalle, al log.

POST /embeddings/compare: varias estrategias de chunking sobre los mismos presupuestos, con
sus estadísticas y el top-k de cada una para unas consultas (ver comparison.py). Mismos
códigos de error.

Es un endpoint síncrono (`def`): el SDK de OpenAI que usa el embedder es síncrono, y FastAPI
lo ejecuta en su pool de hilos sin bloquear el resto de peticiones.
"""

from typing import Annotated

import openai
import structlog
from fastapi import APIRouter, Depends, HTTPException

from app.embedding_pipeline.chunker import ChunkingError, JSONStructuralChunker
from app.embedding_pipeline.comparison import ChunkingComparator
from app.embedding_pipeline.embedder import (
    EmbeddingsNotConfigured,
    OpenAIEmbedder,
    estimate_cost_usd,
)
from app.embedding_pipeline.schemas import (
    CompareRequest,
    CompareResponse,
    IngestRequest,
    IngestResponse,
    IngestStats,
)
from app.embedding_pipeline.strategies import build_chunker

log = structlog.get_logger(module=__name__)

router = APIRouter(prefix="/embeddings", tags=["embeddings"])


def get_embedder() -> OpenAIEmbedder:
    try:
        return OpenAIEmbedder()
    except EmbeddingsNotConfigured as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


ERROR_RESPONSES = {
    500: {"description": "Error de la API de OpenAI"},
    503: {"description": "Falta OPENAI_API_KEY"},
}


@router.post("/ingest", response_model=IngestResponse, responses=ERROR_RESPONSES)
def ingest(
    request: IngestRequest, embedder: Annotated[OpenAIEmbedder, Depends(get_embedder)]
) -> IngestResponse:
    chunks = JSONStructuralChunker().chunk(request.budgets)
    try:
        embedded = embedder.embed_many(chunks)
    except openai.OpenAIError as e:
        log.error("embedding_ingest_failed", error_type=type(e).__name__, error=str(e))
        raise HTTPException(
            status_code=500, detail="No se han podido generar los embeddings"
        ) from e
    total_tokens = sum(c.token_count for c in chunks)
    stats = IngestStats(
        total_budgets=len(request.budgets),
        total_chunks=len(embedded),
        total_tokens=total_tokens,
        estimated_cost_usd=estimate_cost_usd(total_tokens),
    )
    log.info("embedding_ingest_completed", **stats.model_dump())
    return IngestResponse(chunks=embedded, stats=stats)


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
