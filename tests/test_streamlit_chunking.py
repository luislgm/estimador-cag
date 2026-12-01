"""Página de comparación de chunking de Streamlit, con la API simulada."""

from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from streamlit.testing.v1 import AppTest

PAGE = str(Path(__file__).resolve().parent.parent / "pages" / "2_Chunking.py")

STATS = {
    "chunks": 54,
    "tokens_min": 66,
    "tokens_p50": 79.5,
    "tokens_p95": 99.5,
    "tokens_max": 1391,
    "orphan_chunks": 0,
    "obese_chunks": 1,
    "ingestion_api_calls": 0,
    "ingestion_cost_usd": 0.0,
    "embedding_cost_usd": 0.000113,
    "chunking_seconds": 0.3,
}
TOP = [{"chunk_id": "BUD-2024-001::AUTH-001", "similarity": 0.568, "preview": "[Project: …"}]


class FakeApi:
    def __init__(self):
        self.status = 200
        self.down = False
        self.posts = []

    def post(self, url, json=None, **kwargs):
        if self.down:
            raise httpx.ConnectError("API caída")
        self.posts.append((url, json))
        if self.status != 200:
            return httpx.Response(self.status, json={"detail": "falta OPENAI_API_KEY"})
        return httpx.Response(
            200,
            json={
                "stats": [{"strategy": s, **STATS} for s in json["strategies"]],
                "results": [
                    {"query": q, "strategy": s, "top": TOP}
                    for s in json["strategies"]
                    for q in json["queries"]
                ],
            },
        )


@pytest.fixture(autouse=True)
def api(monkeypatch):
    monkeypatch.setenv("ESTIMATOR_API_URL", "http://api-test:8000")
    fake = FakeApi()
    with patch("httpx.post", fake.post):
        yield fake


def compare(strategies=None, queries=None) -> AppTest:
    at = AppTest.from_file(PAGE, default_timeout=30).run()
    if strategies is not None:
        at.multiselect[0].set_value(strategies)
    if queries is not None:
        at.text_area[0].set_value(queries)
    return at.button[0].click().run()


def test_sends_the_sample_budgets_and_shows_the_results(api):
    at = compare(strategies=["structural", "recursive"], queries="auth\n\npayments")

    assert not at.exception
    url, payload = api.posts[0]
    assert url == "http://api-test:8000/embeddings/compare"
    assert len(payload["budgets"]) == 16
    assert payload["strategies"] == ["structural", "recursive"]
    assert payload["queries"] == ["auth", "payments"]
    stats = at.dataframe[0].value
    assert list(stats["Estrategia"]) == ["structural", "recursive"]
    assert [e.label for e in at.expander] == ["auth", "payments"]
    assert list(at.dataframe[1].value["Chunk"]) == ["BUD-2024-001::AUTH-001"] * 2


def test_defaults_are_the_free_strategies_and_the_test_queries(api):
    compare()

    _, payload = api.posts[0]
    assert "propositional" not in payload["strategies"]
    assert payload["queries"][0] == "OAuth authentication for fintech mobile app"


def test_requires_a_strategy(api):
    at = compare(strategies=[])

    assert api.posts == []
    assert "al menos una estrategia" in at.warning[0].value


def test_shows_api_errors(api):
    api.status = 503

    at = compare()

    assert "503" in at.error[0].value and "OPENAI_API_KEY" in at.error[0].value


def test_shows_connection_errors(api):
    api.down = True

    at = compare()

    assert "No se puede conectar" in at.error[0].value
