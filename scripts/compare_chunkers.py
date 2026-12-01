"""Compara estrategias de chunking sobre los presupuestos de ejemplo.

Trocea data/budgets_sample.json con cada estrategia, embebe los chunks y muestra las
estadísticas del corpus y el top-k por coseno de las consultas de data/test_queries.json.
Con --output escribe el informe en Markdown. Es lo mismo que POST /embeddings/compare, sin
pasar por la API.

    uv run python scripts/compare_chunkers.py                       # estrategias gratuitas
    uv run python scripts/compare_chunkers.py --strategies all      # también las de pago
    uv run python scripts/compare_chunkers.py --strategies structural,sentence_window \\
        --query "OAuth authentication for fintech mobile app" --top-k 5
    uv run python scripts/compare_chunkers.py --strategies all --output informe.md

Dentro del contenedor: docker compose exec api python scripts/compare_chunkers.py
"""

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import structlog  # noqa: E402

from app.embedding_pipeline.comparison import ChunkingComparator, to_markdown  # noqa: E402
from app.embedding_pipeline.embedder import OpenAIEmbedder  # noqa: E402
from app.embedding_pipeline.schemas import (  # noqa: E402
    ALL_STRATEGIES,
    FREE_STRATEGIES,
    CompareRequest,
)
from app.embedding_pipeline.strategies import build_chunker  # noqa: E402

DEFAULT_BUDGETS = ROOT / "data" / "budgets_sample.json"
DEFAULT_QUERIES = ROOT / "data" / "test_queries.json"


def parse_strategies(value: str) -> list[str]:
    if value == "all":
        return list(ALL_STRATEGIES)
    if value == "free":
        return list(FREE_STRATEGIES)
    return [s.strip() for s in value.split(",") if s.strip()]


def main(argv: list[str] | None = None, embedder: OpenAIEmbedder | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--strategies",
        default="free",
        help="free (por defecto), all o una lista separada por comas: " + ", ".join(ALL_STRATEGIES),
    )
    parser.add_argument("--budgets", type=Path, default=DEFAULT_BUDGETS)
    parser.add_argument(
        "--query",
        action="append",
        help="Consulta (se puede repetir). Sin ella, las de data/test_queries.json",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--output", type=Path, help="Escribe el informe en Markdown")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):  # la consola de Windows no usa UTF-8 por defecto
        sys.stdout.reconfigure(encoding="utf-8")
    # Solo avisos y errores: los logs de cada lote ensuciarían la salida
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))

    queries = args.query or json.loads(DEFAULT_QUERIES.read_text("utf-8"))
    request = CompareRequest(
        budgets=json.loads(args.budgets.read_text("utf-8")),
        strategies=parse_strategies(args.strategies),
        queries=queries,
        top_k=args.top_k,
    )
    embedder = embedder or OpenAIEmbedder()
    chunkers = [build_chunker(name, embedder) for name in request.strategies]
    report = to_markdown(
        ChunkingComparator(chunkers, embedder).run(request.budgets, request.queries, request.top_k)
    )
    print(report, end="")
    if args.output:
        args.output.write_text(report, encoding="utf-8")
        print(f"\nInforme escrito en {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
