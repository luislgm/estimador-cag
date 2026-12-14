"""Almacén vectorial: migración, POST /embeddings/ingest, POST /search y query_examples.py.

Los tests de base de datos necesitan un Postgres con pgvector de verdad (SQLite no tiene el
tipo vector ni JSONB): se activan con TEST_DATABASE_URL, que en el CI apunta al servicio
postgres del workflow. En local, con el docker compose levantado:

    TEST_DATABASE_URL=postgresql+psycopg://estimador:estimador@localhost:5432/estimador_test

OpenAI se sustituye por un cliente falso con vectores deterministas de 1536 dimensiones.
"""

import copy
import hashlib
import importlib.util
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from fastapi.testclient import TestClient
from pgvector.sqlalchemy import Vector
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from alembic import command
from app.config import get_settings
from app.embedding_pipeline import store
from app.embedding_pipeline.chunker import render_component_text
from app.embedding_pipeline.db import (
    VectorStoreNotConfigured,
    async_database_url,
    get_session,
    get_sessionmaker,
)
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.retrieval import RerankerUnavailable, get_reranker
from app.embedding_pipeline.router import get_embedder
from app.embedding_pipeline.schemas import Budget, SearchRequest
from app.main import app
from app.persistence import Base

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = json.loads((ROOT / "data" / "budgets_sample.json").read_text("utf-8"))
PG_URL = os.getenv("TEST_DATABASE_URL")
needs_postgres = pytest.mark.skipif(not PG_URL, reason="sin TEST_DATABASE_URL (pgvector)")


def vector_1536(text_: str) -> list[float]:
    """Vector determinista: mismo texto, mismo vector; textos distintos, casi ortogonales."""
    rng = random.Random(hashlib.sha256(text_.encode()).hexdigest())
    return [rng.gauss(0, 1) for _ in range(1536)]


class FakeOpenAI:
    def __init__(self):
        self.calls = []
        self.error = None
        self.embeddings = SimpleNamespace(create=self._create)

    def _create(self, model, input):
        self.calls.append(list(input))
        if self.error:
            raise self.error
        data = [SimpleNamespace(index=i, embedding=vector_1536(t)) for i, t in enumerate(input)]
        return SimpleNamespace(data=data, usage=SimpleNamespace(total_tokens=len(input)))


def ingest_payload(budget: dict, source_path: str | None = None) -> dict:
    return {
        "source_path": source_path or f"data/budgets_sample.json#{budget['budget_id']}",
        "document_type": "historical_budget",
        "content": budget,
    }


# --- Sin base de datos ---


def test_async_database_url_switches_the_driver_to_asyncpg():
    url = async_database_url("postgresql+psycopg://u:p@db:5432/estimator")

    assert url == "postgresql+asyncpg://u:p@db:5432/estimator"
    with pytest.raises(VectorStoreNotConfigured, match="DATABASE_URL"):
        async_database_url(None)
    with pytest.raises(VectorStoreNotConfigured, match="Postgres"):
        async_database_url("sqlite:///x.db")


@pytest.mark.parametrize("database_url", [None, "sqlite:///ingest.db"])
def test_endpoints_need_a_postgres_database(monkeypatch, database_url):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    if database_url:
        monkeypatch.setenv("DATABASE_URL", database_url)
    get_settings.cache_clear()
    client = TestClient(app)

    ingest = client.post("/embeddings/ingest", json=ingest_payload(SAMPLE[0]))
    search = client.post("/search", json={"query": "auth"})

    assert ingest.status_code == search.status_code == 503
    assert "almacén vectorial" in ingest.json()["detail"]


def test_endpoints_need_an_openai_key():
    client = TestClient(app)

    assert client.post("/search", json={"query": "auth"}).status_code == 503
    assert client.post("/embeddings/ingest", json=ingest_payload(SAMPLE[0])).status_code == 503


def test_sessionmaker_uses_asyncpg(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@db:5432/estimator")
    get_settings.cache_clear()
    get_sessionmaker.cache_clear()
    try:
        assert get_sessionmaker().kw["bind"].url.drivername == "postgresql+asyncpg"
    finally:
        get_sessionmaker.cache_clear()


def test_search_request_validation():
    assert SearchRequest(query="  auth  ").query == "auth"
    for bad in ({"query": "   "}, {"query": "x" * 2001}, {"query": "auth", "k": 0}):
        with pytest.raises(ValueError):
            SearchRequest(**bad)


# --- Con Postgres + pgvector ---


@pytest.fixture(scope="module")
def migrated():
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("sqlalchemy.url", PG_URL)
    command.downgrade(config, "base")
    command.upgrade(config, "head")
    yield config
    command.downgrade(config, "base")


@pytest.fixture
async def sessions(migrated):
    engine = create_async_engine(async_database_url(PG_URL), poolclass=NullPool)
    async with engine.begin() as connection:
        await connection.execute(text("TRUNCATE documents RESTART IDENTITY CASCADE"))
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
async def api(sessions):
    fake = FakeOpenAI()

    async def session_override():
        async with sessions() as session:
            yield session

    app.dependency_overrides[get_session] = session_override
    app.dependency_overrides[get_embedder] = lambda: OpenAIEmbedder(client=fake)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield SimpleNamespace(client=client, fake=fake, sessions=sessions)
    app.dependency_overrides.clear()


async def count(sessions, model) -> int:
    async with sessions() as session:
        return await session.scalar(select(func.count()).select_from(model))


@needs_postgres
def test_migration_creates_exactly_the_model_schema(migrated):
    engine = create_engine(PG_URL)
    with engine.connect() as connection:
        connection.dialect.ischema_names["vector"] = Vector
        diffs = compare_metadata(
            MigrationContext.configure(connection), [Base.metadata, store.VectorBase.metadata]
        )
        extension = connection.scalar(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        )
        indexes = connection.scalars(
            text("SELECT indexname FROM pg_indexes WHERE tablename IN ('documents', 'chunks')")
        ).all()
    engine.dispose()

    assert diffs == []
    assert extension == "vector"
    assert set(indexes) == {
        "documents_pkey",
        "ix_documents_source_path",
        "chunks_pkey",
        "ix_chunks_document_id",
        "ix_chunks_chunk_type",
        "ix_chunks_metadata_gin",
        "ix_chunks_content_tsv",  # session 10: full-text search (migration 0003)
    }  # ningún índice vectorial: todavía no


@needs_postgres
async def test_ingest_persists_the_document_and_its_chunks(api):
    budget = SAMPLE[0]

    response = await api.client.post("/embeddings/ingest", json=ingest_payload(budget))

    body = response.json()
    assert response.status_code == 200
    assert body["chunks_created"] == len(budget["components"]) == 4
    assert body["embedding_dimension"] == 1536
    assert body["ingestion_time_ms"] >= 0
    assert len(api.fake.calls) == 1  # un solo lote para todos los chunks
    async with api.sessions() as session:
        document = await session.get(store.Document, body["document_id"])
        chunks = (await session.scalars(select(store.Chunk).order_by(store.Chunk.id))).all()
    assert document.source_path == "data/budgets_sample.json#BUD-2024-001"
    assert document.document_type == "historical_budget"
    assert document.meta["budget_id"] == "BUD-2024-001"
    assert document.meta["client"]["sector"] == "finance"
    first = Budget.model_validate(budget)
    assert chunks[0].content == render_component_text(first, first.components[0])
    assert chunks[0].chunk_type == "budget_component"
    assert chunks[0].meta["component_id"] == "AUTH-001"
    assert chunks[0].meta["tech_stack"] == ["ruby_on_rails", "postgresql", "redis"]
    assert list(chunks[0].embedding) == pytest.approx(vector_1536(chunks[0].content), rel=1e-5)


@needs_postgres
async def test_ingesting_the_same_source_twice_returns_409(api):
    first = await api.client.post("/embeddings/ingest", json=ingest_payload(SAMPLE[0]))

    again = await api.client.post("/embeddings/ingest", json=ingest_payload(SAMPLE[0]))

    assert again.status_code == 409
    assert again.json() == {
        "detail": "Document already ingested",
        "document_id": first.json()["document_id"],
    }
    assert await count(api.sessions, store.Document) == 1
    assert await count(api.sessions, store.Chunk) == 4
    assert len(api.fake.calls) == 1  # el duplicado no llega a llamar a OpenAI


@needs_postgres
async def test_concurrent_duplicate_hits_the_unique_index(api, monkeypatch):
    first = await api.client.post("/embeddings/ingest", json=ingest_payload(SAMPLE[0]))
    real_find = store.find_document_id
    calls = []

    async def miss_first(session, source_path):
        # Simula la carrera: la comprobación no lo ve, pero ya está insertado
        calls.append(source_path)
        return None if len(calls) == 1 else await real_find(session, source_path)

    monkeypatch.setattr(store, "find_document_id", miss_first)

    response = await api.client.post("/embeddings/ingest", json=ingest_payload(SAMPLE[0]))

    assert response.status_code == 409
    assert response.json()["document_id"] == first.json()["document_id"]
    assert await count(api.sessions, store.Chunk) == 4


@needs_postgres
async def test_embedding_failure_leaves_nothing_in_the_database(api):
    api.fake.error = openai.APIConnectionError(request=httpx.Request("POST", "https://x"))

    response = await api.client.post("/embeddings/ingest", json=ingest_payload(SAMPLE[0]))

    assert response.status_code == 500
    assert response.json() == {"detail": "No se han podido generar los embeddings"}
    assert await count(api.sessions, store.Document) == 0


@needs_postgres
async def test_invalid_budgets_return_422(api):
    budget = copy.deepcopy(SAMPLE[0])
    budget["total_estimated_hours"] = 1

    response = await api.client.post("/embeddings/ingest", json=ingest_payload(budget))
    missing = await api.client.post("/embeddings/ingest", json={"content": SAMPLE[0]})

    assert response.status_code == missing.status_code == 422


@needs_postgres
async def test_deleting_a_document_deletes_its_chunks(api):
    response = await api.client.post("/embeddings/ingest", json=ingest_payload(SAMPLE[0]))

    async with api.sessions() as session:
        await session.execute(
            text("DELETE FROM documents WHERE id = :id"), {"id": response.json()["document_id"]}
        )
        await session.commit()

    assert await count(api.sessions, store.Chunk) == 0


@needs_postgres
async def test_search_returns_the_nearest_chunks_by_cosine_distance(api):
    for budget in SAMPLE[:3]:
        await api.client.post("/embeddings/ingest", json=ingest_payload(budget))
    budget = Budget.model_validate(SAMPLE[1])
    target = render_component_text(budget, budget.components[2])

    response = await api.client.post("/search", json={"query": target, "k": 3})

    body = response.json()
    assert response.status_code == 200
    assert (body["query"], body["k"]) == (target, 3)
    assert body["search_time_ms"] >= 0
    results = body["results"]
    assert len(results) == 3
    assert results[0]["content"] == target
    assert results[0]["distance"] == pytest.approx(0, abs=1e-6)  # el mismo texto, el mismo vector
    assert results[0]["metadata"]["component_id"] == budget.components[2].component_id
    assert results[0]["chunk_type"] == "budget_component"
    assert [r["distance"] for r in results] == sorted(r["distance"] for r in results)
    assert all(0.5 < r["distance"] < 1.5 for r in results[1:])  # vectores aleatorios: ≈1


@needs_postgres
async def test_search_on_an_empty_store_returns_no_results(api):
    response = await api.client.post("/search", json={"query": "anything"})

    assert response.status_code == 200
    assert response.json()["results"] == []
    assert response.json()["k"] == 5


@needs_postgres
async def test_search_embedding_failure_returns_500(api):
    api.fake.error = openai.APIConnectionError(request=httpx.Request("POST", "https://x"))

    response = await api.client.post("/search", json={"query": "auth"})

    assert response.status_code == 500


# --- Session 10: full-text branch, hybrid search and reranking ---


class FakeReranker:
    """Scores 1.0 the chunks that contain `favourite`, 0.0 the rest."""

    model_name = "fake"

    def __init__(self, favourite: str, error: Exception | None = None):
        self.favourite = favourite
        self.error = error
        self.calls = []

    def score(self, query, documents):
        if self.error:
            raise self.error
        self.calls.append(list(documents))
        return [1.0 if self.favourite in d else 0.0 for d in documents]


async def ingest_sample(api, budgets=3):
    for budget in SAMPLE[:budgets]:
        await api.client.post("/embeddings/ingest", json=ingest_payload(budget))


@needs_postgres
async def test_generated_tsvector_is_stemmed_with_the_english_configuration(api):
    await ingest_sample(api, budgets=1)

    async with api.sessions() as session:
        tsv = await session.scalar(text("SELECT content_tsv::text FROM chunks ORDER BY id LIMIT 1"))

    assert "'authent'" in tsv  # "authentication" stemmed
    assert "'the'" not in tsv  # stop word dropped


@needs_postgres
async def test_keyword_chunks_matches_any_word_and_ranks_by_overlap(api):
    await ingest_sample(api)

    async with api.sessions() as session:
        rows = await store.keyword_chunks(session, "PSD2 open banking connectors", 5)
        nothing = await store.keyword_chunks(session, "the and of", 5)

    assert rows[0].meta["component_id"] == "PSD2-002"
    assert [r.rank for r in rows] == sorted((r.rank for r in rows), reverse=True)
    assert len(rows) > 1  # OR semantics: chunks sharing only some words match too
    assert nothing == []  # only stop words: no lexemes, no matches


@needs_postgres
async def test_nearest_chunks_raises_ef_search_for_a_wide_recall(api):
    await ingest_sample(api, budgets=1)

    async with api.sessions() as session:
        await store.nearest_chunks(session, vector_1536("q"), 50)
        ef_search = await session.scalar(text("SELECT current_setting('hnsw.ef_search')"))

    assert ef_search == "50"


@needs_postgres
async def test_search_hybrid_mode_fuses_both_branches(api):
    await ingest_sample(api)

    response = await api.client.post(
        "/search", json={"query": "PSD2 open banking connectors", "k": 5, "mode": "hybrid"}
    )

    body = response.json()
    assert response.status_code == 200
    assert (body["mode"], body["rerank"]) == ("hybrid", False)
    assert {"vector_ms", "keyword_ms", "total_ms"} <= set(body["timings_ms"])
    results = body["results"]
    assert len(results) == 5
    assert "PSD2-002" in [r["metadata"]["component_id"] for r in results]
    assert [r["rrf_score"] for r in results] == sorted(
        (r["rrf_score"] for r in results), reverse=True
    )
    assert any(r["keyword_rank"] is not None for r in results)


@needs_postgres
async def test_search_rerank_reorders_a_wide_recall(api):
    await ingest_sample(api)
    fake = FakeReranker(favourite="Settlement reconciliation")
    app.dependency_overrides[get_reranker] = lambda: fake

    response = await api.client.post("/search", json={"query": "payments", "k": 2, "rerank": True})

    body = response.json()
    assert response.status_code == 200
    assert (body["mode"], body["rerank"]) == ("vector", True)
    assert "Settlement reconciliation" in body["results"][0]["content"]
    assert body["results"][0]["rerank_score"] == 1.0
    assert len(fake.calls[0]) == 12  # recall_k=50 > 12 chunks: the whole store is rescored
    assert "rerank_ms" in body["timings_ms"]


@needs_postgres
async def test_search_defaults_come_from_the_configuration(api, monkeypatch):
    await ingest_sample(api, budgets=1)
    fake = FakeReranker(favourite="PSD2")
    app.dependency_overrides[get_reranker] = lambda: fake
    monkeypatch.setenv("SEARCH_MODE", "hybrid")
    monkeypatch.setenv("RERANK_ENABLED", "true")
    get_settings.cache_clear()
    try:
        configured = (await api.client.post("/search", json={"query": "banking"})).json()
        overridden = (
            await api.client.post(
                "/search", json={"query": "banking", "mode": "vector", "rerank": False}
            )
        ).json()
    finally:
        get_settings.cache_clear()

    assert (configured["mode"], configured["rerank"]) == ("hybrid", True)
    assert (overridden["mode"], overridden["rerank"]) == ("vector", False)


@needs_postgres
async def test_search_rerank_without_the_extra_returns_503(api):
    await ingest_sample(api, budgets=1)
    missing = FakeReranker("x", error=RerankerUnavailable("uv sync --extra rerank"))
    app.dependency_overrides[get_reranker] = lambda: missing

    response = await api.client.post("/search", json={"query": "auth", "rerank": True})

    assert response.status_code == 503
    assert "--extra rerank" in response.json()["detail"]


@needs_postgres
async def test_real_session_dependency_connects_to_postgres(monkeypatch, migrated):
    monkeypatch.setenv("DATABASE_URL", PG_URL)
    get_settings.cache_clear()
    get_sessionmaker.cache_clear()
    try:
        sessions = get_session()
        session = await anext(sessions)
        assert await session.scalar(text("SELECT 1")) == 1
        await sessions.aclose()
        await get_sessionmaker().kw["bind"].dispose()
    finally:
        get_sessionmaker.cache_clear()


# --- query_examples.py ---


def load_script():
    path = ROOT / "scripts" / "query_examples.py"
    spec = importlib.util.spec_from_file_location("query_examples", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_api(searches: list, ingested: list, existing=("BUD-2024-002",)) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path == "/embeddings/ingest":
            ingested.append(body["source_path"])
            budget_id = body["content"]["budget_id"]
            if budget_id in existing:
                return httpx.Response(409, json={"detail": "Document already ingested"})
            return httpx.Response(200, json={"document_id": len(ingested)})
        searches.append(body)
        hit = {
            "chunk_id": 7,
            "document_id": 1,
            "chunk_type": "budget_component",
            "content": "[Project: Mobile banking API]\n[Client sector: finance]\n\n"
            "Component: OAuth 2.0 authentication backend\nDescription: " + "x" * 200,
            "distance": 0.41081,
            "metadata": {},
        }
        results = [] if "restaurant" in body["query"] else [hit]
        payload = {"query": body["query"], "k": body["k"], "search_time_ms": 9}
        return httpx.Response(200, json=payload | {"results": results})

    return httpx.Client(transport=httpx.MockTransport(handler), base_url="http://api")


def test_query_examples_runs_the_five_queries(capsys):
    searches, ingested = [], []

    code = load_script().main(["--k", "3"], client=fake_api(searches, ingested))

    out = capsys.readouterr().out
    assert code == 0 and ingested == []
    assert len(searches) == 5 and all(s["k"] == 3 for s in searches)
    assert "[Componente conocido] REST API development with JWT authentication" in out
    assert "1. chunk    7 · distancia 0.4108 · budget_component" in out
    assert "Proyecto: Mobile banking API" in out
    assert "Component: OAuth 2.0 authentication backend Description: xxx" in out
    assert "(sin resultados" in out  # la de restaurantes, en el fake


def test_query_examples_ingests_the_corpus_first(capsys):
    searches, ingested = [], []

    load_script().main(["--ingest"], client=fake_api(searches, ingested))

    out = capsys.readouterr().out
    assert len(ingested) == len(SAMPLE)
    assert ingested[0] == "data/budgets_sample.json#BUD-2024-001"
    assert f"Ingesta: {len(SAMPLE) - 1} presupuestos nuevos, 1 ya estaban." in out


def test_split_chunk_without_header():
    assert load_script().split_chunk("texto suelto") == ("", "texto suelto")
