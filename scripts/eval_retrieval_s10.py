"""Session 10: the four retrieval configurations against the golden set.

    A  vector          no rerank
    B  hybrid (RRF)    no rerank
    C  vector          rerank (top-recall_k -> cross-encoder -> top-5)
    D  hybrid (RRF)    rerank

For each configuration and query it measures precision@5 (share of the 5 results whose
budget_id is annotated as relevant in evals/golden_retrieval.json), hit@1 (is the first
result relevant?) and the retrieval latency. Every configuration calls the same
pipeline.retrieve that POST /search uses.

Latency: each query is embedded once with OpenAI and the vector is reused by the four
configurations, so the embedding call (network, the same for all of them) is measured
separately and does not add noise to the comparison. Retrieval is timed over --repeat runs
after one warm-up run, and the median is reported. The reranker model is loaded before
timing; its load time is reported apart (it is paid once per process, not per query).

Needs the corpus ingested (scripts/query_examples.py ingests it), migration 0003 applied,
OPENAI_API_KEY, DATABASE_URL and the rerank extra:

    uv run --extra rerank python scripts/eval_retrieval_s10.py --output evals/RETRIEVAL_S10.md
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import func, select

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.embedding_pipeline import store  # noqa: E402
from app.embedding_pipeline.db import get_sessionmaker  # noqa: E402
from app.embedding_pipeline.embedder import OpenAIEmbedder  # noqa: E402
from app.embedding_pipeline.retrieval import get_reranker, retrieve  # noqa: E402

GOLDEN = ROOT / "evals" / "golden_retrieval.json"
TOP_K = 5
CONFIGS = {
    "A": ("vector", False),
    "B": ("hybrid", False),
    "C": ("vector", True),
    "D": ("hybrid", True),
}
LABELS = {
    "A": "Vector, no rerank",
    "B": "Hybrid (RRF), no rerank",
    "C": "Vector + rerank",
    "D": "Hybrid (RRF) + rerank",
}


@dataclass
class QueryRun:
    query_id: str
    precision: float
    hit_at_1: bool
    budgets: list[str]  # budget_id of each of the top-5, in order
    relevant: list[bool]
    latencies_ms: list[float] = field(default_factory=list)
    rerank_ms: list[float] = field(default_factory=list)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(q * (len(ordered) - 1)))
    return ordered[index]


async def run_config(
    sessions, golden, vectors, name: str, repeat: int, recall_k: int, rrf_k: int, reranker
) -> list[QueryRun]:
    mode, rerank = CONFIGS[name]
    runs = []
    async with sessions() as session:
        for item in golden:
            relevant = set(item["relevant_budgets"])

            async def once(item=item):
                return await retrieve(
                    session,
                    query=item["query"],
                    query_vector=vectors[item["id"]],
                    k=TOP_K,
                    mode=mode,
                    rerank=rerank,
                    recall_k=recall_k,
                    rrf_k=rrf_k,
                    reranker=reranker if rerank else None,
                )

            result = await once()  # warm-up run, also the one scored (retrieval is deterministic)
            budgets = [chunk.meta["budget_id"] for chunk in result.chunks]
            marks = [budget in relevant for budget in budgets]
            run = QueryRun(
                query_id=item["id"],
                precision=sum(marks) / TOP_K,
                hit_at_1=bool(marks) and marks[0],
                budgets=budgets,
                relevant=marks,
            )
            for _ in range(repeat):
                timed = await once()
                run.latencies_ms.append(timed.timings_ms["total_ms"])
                run.rerank_ms.append(timed.timings_ms.get("rerank_ms", 0.0))
            runs.append(run)
            await session.commit()  # end the transaction (SET LOCAL hnsw.ef_search)
    return runs


def report(results, golden, embed_ms, load_s, args) -> str:
    lines = [
        "| Config | Search | Rerank | Precision@5 | Hit@1 | Latency p50 (ms) "
        "| Latency p95 (ms) | Rerank p50 (ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, runs in results.items():
        mode, rerank = CONFIGS[name]
        latencies = [ms for run in runs for ms in run.latencies_ms]
        reranks = [ms for run in runs for ms in run.rerank_ms]
        precision = statistics.mean(run.precision for run in runs)
        hits = sum(run.hit_at_1 for run in runs)
        search = "Hybrid" if mode == "hybrid" else "Vector"
        lines.append(
            f"| {name} | {search} | {'Yes' if rerank else 'No'} "
            f"| {precision:.2f} | {hits}/{len(runs)} | {percentile(latencies, 0.5):.1f} "
            f"| {percentile(latencies, 0.95):.1f} | {percentile(reranks, 0.5):.1f} |"
        )
    lines += [
        "",
        f"Retrieval latency only, {args.repeat} timed runs per query after a warm-up "
        f"({args.repeat * len(golden)} per configuration). Query embedding (OpenAI, the same "
        f"for all configurations): median {statistics.median(embed_ms):.0f} ms. "
        f"Reranker model load: {load_s:.1f} s, once per process. "
        f"recall_k={args.recall_k}, rrf_k={args.rrf_k}, k={TOP_K}.",
        "",
        "## Precision@5 per query",
        "",
        "| Query | " + " | ".join(results) + " |",
        "|---|" + "---:|" * len(results),
    ]
    for index, item in enumerate(golden):
        row = " | ".join(f"{results[name][index].precision:.1f}" for name in results)
        lines.append(f"| {item['id']} | {row} |")
    lines += ["", "## Top-5 per query (budget_id, * = relevant)", ""]
    for index, item in enumerate(golden):
        lines.append(f"**{item['id']}**: {item['query']}")
        lines.append(f"Relevant: {', '.join(item['relevant_budgets'])}")
        lines.append("")
        for name in results:
            run = results[name][index]
            shown = " · ".join(
                f"{budget[4:]}{'*' if ok else ''}"
                for budget, ok in zip(run.budgets, run.relevant, strict=True)
            )
            lines.append(f"- {name}: {shown}")
        lines.append("")
    return "\n".join(lines)


async def main(args) -> None:
    golden = json.loads(GOLDEN.read_text("utf-8"))["queries"]
    sessions = get_sessionmaker()
    async with sessions() as session:
        chunks = await session.scalar(select(func.count()).select_from(store.Chunk))
    if not chunks:
        sys.exit("The vector store is empty: run scripts/query_examples.py first to ingest it")

    embedder = OpenAIEmbedder()
    vectors, embed_ms = {}, []
    for item in golden:
        started = time.perf_counter()
        vectors[item["id"]] = embedder.embed_one(item["query"])
        embed_ms.append((time.perf_counter() - started) * 1000)

    configs = args.configs or list(CONFIGS)
    reranker, load_s = None, 0.0
    if any(CONFIGS[name][1] for name in configs):
        reranker = get_reranker()
        started = time.perf_counter()
        reranker.load()
        load_s = time.perf_counter() - started

    results = {}
    for name in configs:
        results[name] = await run_config(
            sessions, golden, vectors, name, args.repeat, args.recall_k, args.rrf_k, reranker
        )
    text = (
        f"# Session 10 retrieval evaluation ({chunks} chunks, {len(golden)} golden queries)\n\n"
        + report(results, golden, embed_ms, load_s, args)
        + "\n"
    )
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"written to {args.output}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    defaults = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--configs", nargs="*", choices=list(CONFIGS), help="default: all")
    parser.add_argument("--repeat", type=int, default=5, help="timed runs per query")
    parser.add_argument("--recall-k", type=int, default=defaults.search_recall_k)
    parser.add_argument("--rrf-k", type=int, default=defaults.rrf_k)
    parser.add_argument("--output", help="also write the markdown tables to this file")
    asyncio.run(main(parser.parse_args()))
