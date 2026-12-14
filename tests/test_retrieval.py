"""Session 10 retrieval without a database: RRF fusion, the pipeline and the reranker wrapper.

The pipeline is tested with the store functions replaced by fakes that return fixed rankings,
so every configuration (vector/hybrid x rerank) is checked without Postgres or a model. The
database branches themselves are tested against real pgvector in test_vector_store.py.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from app.embedding_pipeline import store
from app.embedding_pipeline.retrieval import pipeline, reranker, verify_reranker
from app.embedding_pipeline.retrieval.fusion import reciprocal_rank_fusion
from app.embedding_pipeline.retrieval.reranker import CrossEncoderReranker, RerankerUnavailable

# --- Reciprocal Rank Fusion ---


def test_rrf_sums_reciprocal_ranks():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]], k=60))

    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)


RANKINGS = [["a", "x", "y", "b"], ["c", "z", "w", "b"]]  # "b" is 4th in both lists


def test_rrf_with_k_60_rewards_agreement_between_rankings():
    # b: 2/64 = 0.031 beats a: 1/61 = 0.016 (1st, but in one list only)
    assert reciprocal_rank_fusion(RANKINGS, k=60)[0][0] == "b"


def test_rrf_with_a_small_k_rewards_top_positions():
    # k=1 -> a: 1/2 = 0.5 beats b: 2/5 = 0.4
    fused = dict(reciprocal_rank_fusion(RANKINGS, k=1))

    assert fused["a"] == pytest.approx(0.5) and fused["b"] == pytest.approx(0.4)
    assert fused["a"] > fused["b"]


def test_rrf_ties_keep_first_seen_order_and_ignores_duplicates():
    fused = reciprocal_rank_fusion([["x", "y", "x"], ["y", "x"]], k=60)

    assert [item for item, _ in fused] == ["x", "y"]  # same score: first seen first
    assert dict(fused)["x"] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_handles_empty_rankings_and_rejects_bad_k():
    assert reciprocal_rank_fusion([[], []]) == []
    with pytest.raises(ValueError, match="k must be"):
        reciprocal_rank_fusion([["a"]], k=0)


# --- Pipeline with fake branches ---


def row(chunk_id: int, **signal) -> SimpleNamespace:
    return SimpleNamespace(
        id=chunk_id,
        document_id=chunk_id // 10,
        chunk_type="budget_component",
        content=f"chunk {chunk_id}",
        meta={"budget_id": f"BUD-{chunk_id // 10}"},
        **signal,
    )


VECTOR = [
    row(11, distance=0.1),
    row(12, distance=0.2),
    row(21, distance=0.3),
    row(31, distance=0.4),
]
KEYWORD = [row(31, rank=0.9), row(41, rank=0.5), row(11, rank=0.1)]


class FakeReranker:
    model_name = "fake"

    def __init__(self, preferred: list[int]):
        self.preferred = preferred
        self.calls = []

    def score(self, query, documents):
        self.calls.append((query, list(documents)))
        ids = [int(text.split()[1]) for text in documents]
        return [10.0 - self.preferred.index(i) if i in self.preferred else 0.0 for i in ids]


@pytest.fixture
def branches(monkeypatch):
    calls = {"vector": [], "keyword": []}

    async def fake_nearest(session, query_vector, k):
        calls["vector"].append(k)
        return VECTOR[:k]

    async def fake_keyword(session, query, k):
        calls["keyword"].append((query, k))
        return KEYWORD[:k]

    monkeypatch.setattr(store, "nearest_chunks", fake_nearest)
    monkeypatch.setattr(store, "keyword_chunks", fake_keyword)
    return calls


async def run(mode, rerank, k=2, recall_k=4, reranker_=None):
    return await pipeline.retrieve(
        None,
        query="q",
        query_vector=[0.0],
        k=k,
        mode=mode,
        rerank=rerank,
        recall_k=recall_k,
        rrf_k=60,
        reranker=reranker_,
    )


async def test_config_a_vector_only_asks_for_k_rows(branches):
    result = await run("vector", False)

    assert [c.id for c in result.chunks] == [11, 12]
    assert branches == {"vector": [2], "keyword": []}  # the session 8 behaviour
    assert result.chunks[0].distance == 0.1
    assert result.chunks[0].rrf_score is None and result.chunks[0].rerank_score is None
    assert set(result.timings_ms) == {"vector_ms", "total_ms"}
    assert (result.mode, result.rerank, result.candidates) == ("vector", False, 2)


async def test_config_b_hybrid_fuses_both_branches(branches):
    result = await run("hybrid", False, k=3)

    # 11: 1st + 3rd; 31: 4th + 1st; 12: 2nd vector only -> 11, 31, 12
    assert [c.id for c in result.chunks] == [11, 31, 12]
    assert branches["vector"] == [4] and branches["keyword"] == [("q", 4)]
    eleven = result.chunks[0]
    assert (eleven.distance, eleven.keyword_rank) == (0.1, 0.1)
    assert eleven.rrf_score == pytest.approx(1 / 61 + 1 / 63, abs=1e-6)
    assert "keyword_ms" in result.timings_ms


async def test_hybrid_keeps_chunks_found_only_by_keywords(branches):
    result = await run("hybrid", False, k=5)

    only_keyword = next(c for c in result.chunks if c.id == 41)
    assert only_keyword.distance is None
    assert only_keyword.keyword_rank == 0.5
    assert result.candidates == 5  # depth = max(k=5, recall_k=4): 4 vector + 1 keyword-only


async def test_hybrid_cuts_the_fused_list_at_recall_k(branches):
    result = await run("hybrid", True, k=2, recall_k=3, reranker_=FakeReranker([]))

    assert result.candidates == 3


async def test_config_c_reranks_the_wide_vector_recall(branches):
    fake = FakeReranker(preferred=[31, 21])

    result = await run("vector", True, k=2, reranker_=fake)

    assert [c.id for c in result.chunks] == [31, 21]
    assert branches["vector"] == [4]  # recall_k, not k
    assert fake.calls == [("q", ["chunk 11", "chunk 12", "chunk 21", "chunk 31"])]
    assert result.chunks[0].rerank_score == 10.0
    assert "rerank_ms" in result.timings_ms


async def test_config_d_reranks_the_fused_candidates(branches):
    fake = FakeReranker(preferred=[41])

    result = await run("hybrid", True, k=2, recall_k=5, reranker_=fake)

    assert result.chunks[0].id == 41  # keyword-only chunk promoted by the cross-encoder
    assert len(fake.calls[0][1]) == 5
    # equal scores keep the fused (recall) order
    assert result.chunks[1].id == 11


async def test_rerank_without_a_reranker_is_a_programming_error(branches):
    with pytest.raises(ValueError, match="needs a reranker"):
        await run("vector", True)


# --- Cross-encoder wrapper ---


@pytest.fixture
def fake_sentence_transformers(monkeypatch):
    loaded = []

    class FakeCrossEncoder:
        def __init__(self, name):
            loaded.append(name)

        def predict(self, pairs):
            return [float(len(document)) for _query, document in pairs]

    module = ModuleType("sentence_transformers")
    module.CrossEncoder = FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return loaded


def test_cross_encoder_loads_lazily_once_and_scores_in_order(fake_sentence_transformers):
    model = CrossEncoderReranker("some/model")

    assert fake_sentence_transformers == []  # nothing loaded on construction
    assert model.score("q", ["aaa", "a", "aa"]) == [3.0, 1.0, 2.0]
    assert model.score("q", []) == []
    model.load()
    assert fake_sentence_transformers == ["some/model"]


def test_cross_encoder_without_the_extra_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import fails

    with pytest.raises(RerankerUnavailable, match="--extra rerank"):
        CrossEncoderReranker("some/model").load()


def test_get_reranker_uses_the_configured_model(monkeypatch):
    reranker.get_reranker.cache_clear()
    monkeypatch.setenv("RERANKER_MODEL", "my/model")
    from app.config import get_settings

    get_settings.cache_clear()
    try:
        assert reranker.get_reranker().model_name == "my/model"
    finally:
        get_settings.cache_clear()
        reranker.get_reranker.cache_clear()


def test_verify_reranker_succeeds_when_the_relevant_text_wins(
    monkeypatch, capsys, fake_sentence_transformers
):
    reranker.get_reranker.cache_clear()
    # the fake scores by length: make the relevant document the longest
    monkeypatch.setattr(verify_reranker, "DOCUMENTS", ["long relevant text", "short", "tiny"])

    assert verify_reranker.main() == 0
    assert "OK" in capsys.readouterr().out
    reranker.get_reranker.cache_clear()


def test_verify_reranker_fails_on_a_bad_ranking_or_missing_extra(
    monkeypatch, capsys, fake_sentence_transformers
):
    reranker.get_reranker.cache_clear()
    monkeypatch.setattr(verify_reranker, "DOCUMENTS", ["x", "much longer irrelevant text"])
    assert verify_reranker.main() == 1
    assert "not ranked first" in capsys.readouterr().out

    reranker.get_reranker.cache_clear()
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    assert verify_reranker.main() == 1
    assert "FAILED" in capsys.readouterr().out
    reranker.get_reranker.cache_clear()


def test_cross_encoder_second_loader_reuses_the_model_loaded_meanwhile(
    fake_sentence_transformers,
):
    import threading

    model = CrossEncoderReranker("some/model")
    model._load_lock.acquire()  # a first loader is busy loading
    waiter = threading.Thread(target=model.load)
    waiter.start()
    loaded_elsewhere = object()
    model._model = loaded_elsewhere  # the first loader finishes
    model._load_lock.release()
    waiter.join(timeout=5)

    assert model._model is loaded_elsewhere
    assert fake_sentence_transformers == []  # the waiting thread did not load it again
