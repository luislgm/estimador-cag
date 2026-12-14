"""Check that the reranking model downloads, loads and scores sensibly.

    uv run --extra rerank python -m app.embedding_pipeline.retrieval.verify_reranker
    docker compose exec api python -m app.embedding_pipeline.retrieval.verify_reranker

The first run downloads the model from Hugging Face (about 470 MB). Exits with status 1 if
the model cannot be loaded or if it does not rank an obviously relevant text first.
"""

import sys
import time

from app.embedding_pipeline.retrieval.reranker import RerankerUnavailable, get_reranker

QUERY = "online shop with product catalog, cart and card checkout"
DOCUMENTS = [
    "Component: Cart and checkout service. Stateless cart service with promotion engine, "
    "tax calculation and a checkout orchestration that integrates the payment provider.",
    "Component: Predictive maintenance models. Failure prediction models trained on sensor "
    "telemetry from factory machines.",
    "Component: Clinical alerting engine. Rules engine that raises alerts to the care team "
    "when patient vitals cross thresholds.",
]


def main() -> int:
    reranker = get_reranker()
    print(f"model: {reranker.model_name}")
    started = time.perf_counter()
    try:
        reranker.load()
    except RerankerUnavailable as e:
        print(f"FAILED: {e}")
        return 1
    print(f"loaded in {time.perf_counter() - started:.1f} s")
    started = time.perf_counter()
    scores = reranker.score(QUERY, DOCUMENTS)
    print(f"scored {len(DOCUMENTS)} pairs in {(time.perf_counter() - started) * 1000:.0f} ms")
    for score, document in sorted(zip(scores, DOCUMENTS, strict=True), reverse=True):
        print(f"  {score:8.3f}  {document[:70]}")
    if scores[0] != max(scores):
        print("FAILED: the relevant document is not ranked first")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
