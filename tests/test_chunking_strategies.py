"""Estrategias de chunking, comparador, POST /embeddings/compare y compare_chunkers.py (sin red)."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.embedding_pipeline.chunker import (
    Chunker,
    ChunkingError,
    JSONStructuralChunker,
    count_tokens,
    make_chunk,
    serialize_budget,
)
from app.embedding_pipeline.comparison import ChunkingComparator, preview, to_markdown
from app.embedding_pipeline.embedder import OpenAIEmbedder, estimate_cost_usd
from app.embedding_pipeline.router import get_embedder
from app.embedding_pipeline.schemas import ALL_STRATEGIES, Budget, CompareRequest
from app.embedding_pipeline.strategies import build_chunker
from app.embedding_pipeline.strategies.contextual_retrieval import ContextualRetrievalChunker
from app.embedding_pipeline.strategies.fixed_size import FixedSizeChunker
from app.embedding_pipeline.strategies.hierarchical import HierarchicalChunker
from app.embedding_pipeline.strategies.llm import llm_cost_usd
from app.embedding_pipeline.strategies.propositional import (
    SYSTEM_PROMPT,
    PropositionalChunker,
    Propositions,
)
from app.embedding_pipeline.strategies.recursive import RecursiveChunker, split_recursive
from app.embedding_pipeline.strategies.semantic import SemanticChunker, semantic_groups
from app.embedding_pipeline.strategies.sentence_window import SentenceWindowChunker
from app.embedding_pipeline.strategies.text import percentile, split_sentences
from app.main import app

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = json.loads((ROOT / "data" / "budgets_sample.json").read_text("utf-8"))
BUDGETS = [Budget.model_validate(b) for b in SAMPLE]
FIRST = BUDGETS[0]  # BUD-2024-001: 4 componentes
MONOLITH = next(b for b in BUDGETS if b.budget_id == "BUD-2024-016")
USAGE = SimpleNamespace(prompt_tokens=1000, completion_tokens=100, total_tokens=1100)


def vector(text: str) -> list[float]:
    """Vector determinista y no nulo: textos parecidos en letras, vectores parecidos."""
    return [text.count("a") + 1.0, text.count("e") + 1.0, text.count("o") + 1.0]


class FakeOpenAI:
    """Imita lo que usan el embedder y las estrategias: embeddings, chat y structured outputs."""

    def __init__(self, propositions="auto", context="Context of the chunk.", error=None):
        self.propositions = propositions
        self.context = context
        self.error = error
        self.embedding_calls = []
        self.chat_calls = []
        self.embeddings = SimpleNamespace(create=self._embed)
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(parse=self._parse, create=self._create)
        )

    def with_options(self, **kwargs):
        return self

    def _embed(self, model, input):
        self.embedding_calls.append(list(input))
        if self.error:
            raise self.error
        data = [SimpleNamespace(index=i, embedding=vector(t)) for i, t in enumerate(input)]
        return SimpleNamespace(data=data, usage=SimpleNamespace(total_tokens=len(input)))

    def _parse(self, model, messages, response_format):
        self.chat_calls.append(messages)
        if self.propositions == "auto":
            component = messages[1]["content"].split("Component: ")[1].split("\n")[0]
            parsed = Propositions(propositions=[f"{component} exists.", f"{component} is built."])
        else:
            parsed = self.propositions
        message = SimpleNamespace(parsed=parsed)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=USAGE)

    def _create(self, model, messages, max_tokens, temperature):
        self.chat_calls.append(messages)
        message = SimpleNamespace(content=self.context)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=USAGE)


def embedder(client=None, batch_size=100) -> OpenAIEmbedder:
    return OpenAIEmbedder(client=client or FakeOpenAI(), batch_size=batch_size)


# --- Utilidades de texto ---


def test_split_sentences_keeps_lines_and_decimals():
    text = "OAuth 2.0 flows with JWT. Rate limiting per client! Why?\nComplexity: high"

    assert split_sentences(text) == [
        "OAuth 2.0 flows with JWT.",
        "Rate limiting per client!",
        "Why?",
        "Complexity: high",
    ]


def test_percentile_interpolates():
    assert percentile([], 50) == 0
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([0, 10], 95) == pytest.approx(9.5)


def test_serialize_budget_has_the_header_and_every_component():
    text = serialize_budget(FIRST)

    assert text.startswith("[Project: Mobile banking API")
    assert "Total estimated hours: 480" in text
    assert all(f"Component: {c.name}" in text for c in FIRST.components)


# --- Estrategias sin llamadas a la API ---


def test_fixed_size_slides_a_window_with_overlap():
    chunks = FixedSizeChunker(size=40, overlap=10).chunk([FIRST])

    assert len(chunks) > 1
    assert [c.chunk_id for c in chunks[:2]] == ["BUD-2024-001::w0", "BUD-2024-001::w1"]
    assert all(c.token_count <= 41 for c in chunks)  # al decodificar puede variar un token
    assert chunks[1].metadata == {
        "budget_id": "BUD-2024-001",
        "client_sector": "finance",
        "main_technology": "ruby_on_rails",
        "year": 2024,
        "position": 1,
    }
    # El final de una ventana es el principio de la siguiente (10 tokens de solape)
    assert chunks[0].text[-15:] in chunks[1].text


def test_fixed_size_short_document_is_one_window():
    assert len(FixedSizeChunker(size=10_000, overlap=0).chunk([FIRST])) == 1


def test_fixed_size_rejects_an_overlap_as_big_as_the_window():
    with pytest.raises(ValueError, match="solape"):
        FixedSizeChunker(size=10, overlap=10)


def test_split_recursive_respects_the_limit_and_keeps_the_text():
    text = serialize_budget(MONOLITH)

    pieces = split_recursive(text, 128)

    assert len(pieces) > 1
    assert all(count_tokens(p) <= 128 for p in pieces)
    assert "".join(pieces) == text  # los separadores viajan con su trozo


def test_split_recursive_short_text_and_hard_cut():
    assert split_recursive("short text", 128) == ["short text"]
    no_separators = "x" * 3000
    pieces = split_recursive(no_separators, 50)
    assert len(pieces) > 1 and "".join(pieces) == no_separators


def test_recursive_chunker_ids_and_no_empty_chunks():
    chunks = RecursiveChunker(size=60).chunk([FIRST])

    assert [c.chunk_id for c in chunks] == [f"BUD-2024-001::r{i}" for i in range(len(chunks))]
    assert all(c.text and c.text == c.text.strip() for c in chunks)


def test_sentence_window_indexes_sentences_and_keeps_the_window():
    chunks = SentenceWindowChunker(window=1).chunk([FIRST])
    auth = [c for c in chunks if c.metadata["component_id"] == "AUTH-001"]

    assert auth[0].chunk_id == "BUD-2024-001::AUTH-001::s0"
    assert auth[0].text == "Component: OAuth 2.0 authentication backend"
    assert auth[1].metadata["window_text"] == " ".join(c.text for c in auth[:3])
    assert auth[-1].text == "Estimated hours: 120"
    assert auth[1].metadata["estimated_hours"] == 120


def test_hierarchical_indexes_the_parent_and_its_children():
    chunks = HierarchicalChunker().chunk([FIRST])

    parent, children = chunks[0], chunks[1:]
    assert parent.chunk_id == "BUD-2024-001::parent"
    assert parent.text == serialize_budget(FIRST)
    assert parent.metadata["level"] == "parent"
    assert [c.chunk_id for c in children] == [
        c.chunk_id for c in JSONStructuralChunker().chunk([FIRST])
    ]
    assert all(c.metadata["parent_chunk_id"] == parent.chunk_id for c in children)


# --- Estrategias que llaman a la API ---


def test_semantic_groups_cut_at_the_biggest_jumps():
    sentences = ["a", "b", "c", "d"]
    vectors = [[1, 0], [1, 0], [0, 1], [0, 1]]

    assert semantic_groups(sentences, vectors, pct=50) == [["a", "b"], ["c", "d"]]
    assert semantic_groups(["solo"], [[1, 0]]) == [["solo"]]


def test_semantic_chunker_embeds_every_sentence_and_reports_the_cost():
    client = FakeOpenAI()
    chunker = SemanticChunker(embedder(client, batch_size=10), pct=80)

    chunks = chunker.chunk(BUDGETS[:2])

    sentences = [s for b in BUDGETS[:2] for s in split_sentences(serialize_budget(b))]
    assert client.embedding_calls[0] + client.embedding_calls[1] == sentences[:20]
    assert chunker.last_extra_api_calls == len(client.embedding_calls) == -(-len(sentences) // 10)
    assert chunker.last_extra_cost_usd == estimate_cost_usd(sum(count_tokens(s) for s in sentences))
    assert chunks[0].chunk_id == "BUD-2024-001::sem0"
    # No se pierde ni se repite ninguna frase
    assert sum(len(c.text.split("\n")) for c in chunks) == len(sentences)


def test_propositional_chunker_one_call_per_component():
    client = FakeOpenAI()
    chunker = PropositionalChunker(client, "gpt-4o-mini")

    chunks = chunker.chunk([FIRST])

    assert len(client.chat_calls) == chunker.last_extra_api_calls == 4
    assert client.chat_calls[0][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert chunks[0].chunk_id == "BUD-2024-001::AUTH-001::p0"
    assert chunks[0].text == "OAuth 2.0 authentication backend exists."
    assert chunks[1].metadata["proposition_index"] == 1
    assert len(chunks) == 8
    assert chunker.last_extra_cost_usd == pytest.approx(4 * llm_cost_usd("gpt-4o-mini", USAGE))
    assert chunker.last_extra_cost_usd > 0


@pytest.mark.parametrize("parsed", [None, Propositions(propositions=["  "])])
def test_propositional_chunker_fails_without_propositions(parsed):
    client = FakeOpenAI(propositions=parsed)

    with pytest.raises(ChunkingError, match="proposiciones"):
        PropositionalChunker(client, "gpt-4o-mini").chunk([FIRST])


def test_contextual_retrieval_prepends_the_llm_context():
    client = FakeOpenAI(context="  Auth layer of the banking API.  ")
    chunker = ContextualRetrievalChunker(client, "gpt-4o-mini")

    chunks = chunker.chunk([FIRST])

    structural = JSONStructuralChunker().chunk([FIRST])
    assert [c.chunk_id for c in chunks] == [c.chunk_id for c in structural]
    assert chunks[0].text == f"Auth layer of the banking API.\n\n{structural[0].text}"
    assert chunks[0].metadata["context"] == "Auth layer of the banking API."
    # El documento padre va delante, idéntico en las llamadas del mismo presupuesto (caché)
    prompts = [call[0]["content"] for call in client.chat_calls]
    assert all(p.startswith(f"<document>\n{serialize_budget(FIRST)}\n</document>") for p in prompts)
    assert chunker.last_extra_api_calls == 4 and chunker.last_extra_cost_usd > 0


def test_contextual_retrieval_fails_without_context():
    with pytest.raises(ChunkingError, match="contexto"):
        ContextualRetrievalChunker(FakeOpenAI(context=None), "gpt-4o-mini").chunk([FIRST])


def test_llm_cost_of_an_unknown_model_is_zero():
    assert llm_cost_usd("modelo-inventado", USAGE) == 0.0


def test_build_chunker_knows_every_strategy():
    shared = embedder()

    assert [build_chunker(name, shared).name for name in ALL_STRATEGIES] == ALL_STRATEGIES
    with pytest.raises(ValueError, match="desconocida"):
        build_chunker("magic", shared)


# --- Comparador ---


class SizedChunker(Chunker):
    """Chunks de tamaños elegidos, para comprobar huérfanos y obesos."""

    name = "structural"

    def __init__(self, texts):
        self.texts = texts

    def chunk(self, budgets):
        return [make_chunk(f"c{i}", t, {}) for i, t in enumerate(self.texts)]


def test_comparator_stats_and_top_k():
    texts = ["word " * 5, "ooo " * 100, "aaa " * 900]
    ticks = iter([0.0, 1.5])
    client = FakeOpenAI()
    clock = lambda: next(ticks)  # noqa: E731
    comparator = ChunkingComparator([SizedChunker(texts)], embedder(client), clock=clock)

    response = comparator.run(BUDGETS[:1], ["aaa"], k=2)

    stats = response.stats[0]
    tokens = [count_tokens(t) for t in texts]
    assert (stats.chunks, stats.tokens_min, stats.tokens_max) == (3, min(tokens), max(tokens))
    assert (stats.orphan_chunks, stats.obese_chunks) == (1, 1)
    assert stats.embedding_cost_usd == estimate_cost_usd(sum(tokens))
    assert stats.chunking_seconds == 1.5
    assert client.embedding_calls[0] == ["aaa"]  # las consultas, en una sola petición
    top = response.results[0].top
    assert [t.chunk_id for t in top] == ["c2", "c0"]  # "word" lleva menos "o" que "ooo"
    assert top[0].similarity >= top[1].similarity
    assert top[0].preview.endswith("…") and len(top[0].preview) == 160


def test_comparator_without_queries_or_chunks():
    response = ChunkingComparator([SizedChunker([])], embedder()).run(BUDGETS[:1], [])

    assert response.results == []
    assert (response.stats[0].chunks, response.stats[0].tokens_max) == (0, 0)


def test_preview_flattens_whitespace():
    assert preview("a\n\n b   c") == "a b c"


def test_to_markdown_has_the_table_and_the_queries():
    response = ChunkingComparator([JSONStructuralChunker()], embedder()).run(
        BUDGETS[:1], ["payments", "auth"], k=1
    )

    report = to_markdown(response)

    assert report.startswith("| Estrategia | Chunks |")
    assert "| structural | 4 |" in report
    assert "### payments" in report and "### auth" in report
    assert "- **structural**: `BUD-2024-001::" in report


# --- Endpoint ---


@pytest.fixture
def api():
    client = FakeOpenAI()
    app.dependency_overrides[get_embedder] = lambda: embedder(client)
    yield TestClient(app), client
    app.dependency_overrides.clear()


def test_compare_defaults_to_the_free_strategies(api):
    client, _ = api

    response = client.post(
        "/embeddings/compare", json={"budgets": SAMPLE[:2], "queries": ["auth"], "top_k": 2}
    )

    body = response.json()
    assert response.status_code == 200
    assert [s["strategy"] for s in body["stats"]] == [
        "structural",
        "fixed_size",
        "recursive",
        "sentence_window",
        "hierarchical",
    ]
    assert all(s["ingestion_api_calls"] == 0 for s in body["stats"])
    assert len(body["results"]) == 5 and all(len(r["top"]) == 2 for r in body["results"])


def test_compare_with_paid_strategies_and_duplicates(api):
    client, fake = api

    response = client.post(
        "/embeddings/compare",
        json={"budgets": SAMPLE[:1], "strategies": ["propositional", "propositional", "semantic"]},
    )

    assert response.status_code == 200
    assert [s["strategy"] for s in response.json()["stats"]] == ["propositional", "semantic"]
    assert len(fake.chat_calls) == 4


@pytest.mark.parametrize(
    "payload",
    [
        {"budgets": SAMPLE[:1], "strategies": ["magic"]},
        {"budgets": SAMPLE[:1], "strategies": []},
        {"budgets": SAMPLE[:1], "top_k": 0},
        {"budgets": SAMPLE[:1], "queries": ["  "]},
        {"budgets": []},
    ],
)
def test_compare_validation_errors_return_422(api, payload):
    client, _ = api

    assert client.post("/embeddings/compare", json=payload).status_code == 422


def test_compare_api_errors_return_a_generic_500(api):
    client, fake = api
    fake.error = openai.APIConnectionError(request=httpx.Request("POST", "https://x"))

    response = client.post("/embeddings/compare", json={"budgets": SAMPLE[:1]})

    assert response.status_code == 500
    assert response.json() == {"detail": "No se ha podido completar la comparación"}


def test_compare_chunking_errors_return_500(api):
    client, fake = api
    fake.context = ""

    response = client.post(
        "/embeddings/compare",
        json={"budgets": SAMPLE[:1], "strategies": ["contextual_retrieval"]},
    )

    assert response.status_code == 500


def test_compare_without_api_key_returns_503(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    get_settings.cache_clear()

    response = TestClient(app).post("/embeddings/compare", json={"budgets": SAMPLE[:1]})

    assert response.status_code == 503


def test_compare_request_defaults():
    request = CompareRequest(budgets=SAMPLE[:1])

    assert request.strategies[0] == "structural" and "propositional" not in request.strategies
    assert (request.queries, request.top_k) == ([], 3)


# --- compare_chunkers.py ---


def load_script():
    path = ROOT / "scripts" / "compare_chunkers.py"
    spec = importlib.util.spec_from_file_location("compare_chunkers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_compare_chunkers_prints_and_writes_the_report(tmp_path, capsys):
    script = load_script()
    output = tmp_path / "informe.md"

    code = script.main(
        ["--strategies", "structural,recursive", "--query", "auth", "--output", str(output)],
        embedder=embedder(),
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "| structural | 54 |" in out and "| recursive |" in out and "### auth" in out
    assert output.read_text("utf-8") in out


def test_compare_chunkers_uses_the_default_queries(capsys):
    script = load_script()

    script.main(["--strategies", "structural"], embedder=embedder())

    out = capsys.readouterr().out
    queries = json.loads((ROOT / "data" / "test_queries.json").read_text("utf-8"))
    assert all(f"### {q}" in out for q in queries)


def test_parse_strategies():
    script = load_script()

    assert script.parse_strategies("all") == list(ALL_STRATEGIES)
    assert script.parse_strategies("free")[0] == "structural"
    assert script.parse_strategies("semantic, recursive") == ["semantic", "recursive"]
