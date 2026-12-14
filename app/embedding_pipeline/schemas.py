"""Contratos del pipeline de embeddings (Pydantic v2).

El esquema de entrada es el de los presupuestos históricos normalizados del programa
(data/budgets_sample.json). Los validadores rechazan con un 422 lo que no tendría sentido
embeber: un sector desconocido, unas horas totales que no cuadran con los componentes o
una dependencia a un componente que no existe en el presupuesto.
"""

from typing import Annotated, Any, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

Sector = Literal["finance", "ecommerce", "healthcare", "industrial"]
Complexity = Literal["low", "medium", "high"]


class ClientMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    sector: Sector
    country: str = Field(..., pattern=r"^[A-Z]{2}$", description="Código ISO 3166-1 alfa-2")


class BudgetComponent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    component_id: str = Field(..., pattern=r"^[A-Z0-9]+-\d{3}$", examples=["AUTH-001"])
    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    tech_stack: list[str] = Field(default_factory=list)
    estimated_hours: int = Field(..., ge=0)
    complexity: Complexity
    dependencies: list[str] = Field(default_factory=list)


class Budget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    budget_id: str = Field(..., pattern=r"^BUD-\d{4}-\d{3}$", examples=["BUD-2024-014"])
    client_metadata: ClientMetadata
    project_summary: str = Field(..., min_length=1)
    main_technology: str = Field(..., min_length=1)
    year: int = Field(..., ge=2000, le=2100)
    total_estimated_hours: int = Field(..., ge=0)
    components: list[BudgetComponent] = Field(..., min_length=1)

    @model_validator(mode="after")
    def consistent(self) -> "Budget":
        ids = [c.component_id for c in self.components]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{self.budget_id}: component_id repetidos")
        missing = {d for c in self.components for d in c.dependencies} - set(ids)
        if missing:
            raise ValueError(
                f"{self.budget_id}: dependencias a componentes inexistentes: {sorted(missing)}"
            )
        hours = sum(c.estimated_hours for c in self.components)
        if hours != self.total_estimated_hours:
            raise ValueError(
                f"{self.budget_id}: total_estimated_hours es {self.total_estimated_hours} pero "
                f"los componentes suman {hours}"
            )
        return self


class Chunk(BaseModel):
    chunk_id: str = Field(..., description="{budget_id}::{component_id}, trazable al origen")
    text: str = Field(..., description="Lo que se embebe: contexto del presupuesto + componente")
    metadata: dict[str, Any] = Field(..., description="Campos filtrables; no se embeben")
    token_count: int = Field(..., ge=0, description="Tokens del texto (tiktoken)")


class EmbeddedChunk(Chunk):
    embedding: list[float]


class BudgetsRequest(BaseModel):
    budgets: list[Budget] = Field(..., min_length=1)

    @model_validator(mode="after")
    def unique_budgets(self) -> "BudgetsRequest":
        ids = [b.budget_id for b in self.budgets]
        duplicated = sorted({i for i in ids if ids.count(i) > 1})
        if duplicated:
            raise ValueError(f"budget_id repetidos: {duplicated}")
        return self


StrategyName = Literal[
    "structural",
    "fixed_size",
    "recursive",
    "sentence_window",
    "hierarchical",
    "semantic",
    "propositional",
    "contextual_retrieval",
]
# Las que no llaman a ninguna API al trocear: gratis e instantáneas (solo se paga embeberlas)
FREE_STRATEGIES: list[StrategyName] = [
    "structural",
    "fixed_size",
    "recursive",
    "sentence_window",
    "hierarchical",
]
ALL_STRATEGIES: list[StrategyName] = list(get_args(StrategyName))
Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class CompareRequest(BudgetsRequest):
    strategies: list[StrategyName] = Field(
        default_factory=lambda: list(FREE_STRATEGIES),
        min_length=1,
        description="Estrategias a comparar. semantic, propositional y contextual_retrieval "
        "llaman a la API de OpenAI al trocear: cuestan dinero y tardan más.",
    )
    queries: list[Query] = Field(
        default_factory=list, max_length=20, description="Consultas para el top-k por coseno"
    )
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("strategies")
    @classmethod
    def dedupe(cls, strategies: list[StrategyName]) -> list[StrategyName]:
        return list(dict.fromkeys(strategies))


class StrategyStats(BaseModel):
    strategy: StrategyName
    chunks: int
    tokens_min: int
    tokens_p50: float
    tokens_p95: float
    tokens_max: int
    orphan_chunks: int = Field(..., description="Chunks de menos de 20 tokens")
    obese_chunks: int = Field(..., description="Chunks de más de 800 tokens")
    ingestion_api_calls: int = Field(..., description="Llamadas extra a la API al trocear")
    ingestion_cost_usd: float = Field(..., description="Coste de esas llamadas")
    embedding_cost_usd: float = Field(..., description="Coste de embeber los chunks")
    chunking_seconds: float


class TopChunk(BaseModel):
    chunk_id: str
    similarity: float
    preview: str


class QueryResult(BaseModel):
    query: str
    strategy: StrategyName
    top: list[TopChunk]


class CompareResponse(BaseModel):
    stats: list[StrategyStats]
    results: list[QueryResult]


# --- Almacén vectorial (pgvector): ingesta y búsqueda ---


class IngestRequest(BaseModel):
    source_path: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Origen del presupuesto. Es único: identifica el documento y hace la "
        "ingesta idempotente (un segundo intento devuelve 409).",
        examples=["data/budgets/budget_2024_q1_fintech.json"],
    )
    document_type: str = Field(
        default="historical_budget", min_length=1, max_length=50, examples=["historical_budget"]
    )
    content: Budget = Field(..., description="El presupuesto completo, tal cual viene en JSON")


class IngestResponse(BaseModel):
    document_id: int
    chunks_created: int
    embedding_dimension: int
    ingestion_time_ms: int


class SearchRequest(BaseModel):
    query: str = Field(..., examples=["REST API with OAuth authentication for fintech sector"])
    k: int = Field(default=5, ge=1, le=50)
    # Session 10: None = use the configured default (SEARCH_MODE, RERANK_ENABLED)
    mode: Literal["vector", "hybrid"] | None = Field(
        default=None,
        description="vector: cosine k-NN; hybrid: vector + full-text fused with RRF",
    )
    rerank: bool | None = Field(
        default=None,
        description="Rerank a wide recall set (SEARCH_RECALL_K) with a cross-encoder",
    )

    @field_validator("query")
    @classmethod
    def not_blank(cls, query: str) -> str:
        query = query.strip()
        if not query:
            raise ValueError("la consulta no puede estar vacía")
        if len(query) > 2000:
            raise ValueError("la consulta no puede pasar de 2.000 caracteres")
        return query


class SearchResult(BaseModel):
    chunk_id: int
    document_id: int
    chunk_type: str
    content: str
    distance: float | None = Field(
        ...,
        description="Distancia coseno: 0 idénticos, 1 sin relación "
        "(null if only the keyword branch recalled the chunk)",
    )
    metadata: dict[str, Any]
    keyword_rank: float | None = Field(default=None, description="ts_rank_cd (hybrid mode)")
    rrf_score: float | None = Field(default=None, description="Fused RRF score (hybrid mode)")
    rerank_score: float | None = Field(default=None, description="Cross-encoder score")


class SearchResponse(BaseModel):
    query: str
    k: int
    mode: Literal["vector", "hybrid"]
    rerank: bool
    search_time_ms: int
    timings_ms: dict[str, float] = Field(
        default_factory=dict, description="Retrieval stages, embedding excluded"
    )
    results: list[SearchResult]
