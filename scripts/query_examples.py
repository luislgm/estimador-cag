"""Cinco consultas de ejemplo contra POST /search, con el top-5 de cada una.

Cada consulta prueba el corpus desde un ángulo distinto: un componente que existe, la misma
idea con otras palabras, un dominio que no está, una consulta ambigua y una muy específica.
Con --ingest, antes ingiere los presupuestos de data/budgets_sample.json (los que ya estén
devuelven 409 y se saltan).

    uv run python scripts/query_examples.py --ingest
    docker compose exec api python scripts/query_examples.py
    docker compose run --rm api python scripts/query_examples.py

Llama a la API en ESTIMATOR_API_URL (en Docker, http://api:8000) o en --api-url.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
BUDGETS = ROOT / "data" / "budgets_sample.json"
PREVIEW_CHARS = 120

QUERIES = [
    ("Componente conocido", "REST API development with JWT authentication for financial sector"),
    (
        "Reformulación semántica",
        "secure backend service with token-based access control for banking applications",
    ),
    ("Dominio distinto", "mobile application for restaurant reservations"),
    ("Consulta ambigua", "integration with external system"),
    (
        "Consulta muy específica",
        "migration from monolith to microservices architecture using Kubernetes",
    ),
]


def preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def split_chunk(content: str) -> tuple[str, str]:
    """(proyecto, componente). Los chunks empiezan con la cabecera del presupuesto, igual en
    todos sus componentes: los primeros 120 caracteres no dirían qué componente es."""
    header, _, component = content.partition("\n\n")
    project = header.splitlines()[0].removeprefix("[Project: ").removesuffix("]")
    return (project, component) if component else ("", content)


def ingest_corpus(client: httpx.Client) -> None:
    budgets = json.loads(BUDGETS.read_text("utf-8"))
    created = skipped = 0
    for budget in budgets:
        response = client.post(
            "/embeddings/ingest",
            json={
                "source_path": f"data/budgets_sample.json#{budget['budget_id']}",
                "document_type": "historical_budget",
                "content": budget,
            },
        )
        if response.status_code == 409:
            skipped += 1
            continue
        response.raise_for_status()
        created += 1
    print(f"Ingesta: {created} presupuestos nuevos, {skipped} ya estaban.\n")


def print_results(label: str, body: dict) -> None:
    print("=" * 100)
    print(f"[{label}] {body['query']}")
    print(f"k={body['k']} · {body['search_time_ms']} ms")
    print("-" * 100)
    for rank, hit in enumerate(body["results"], start=1):
        print(
            f"{rank}. chunk {hit['chunk_id']:>4} · distancia {hit['distance']:.4f} · "
            f"{hit['chunk_type']}"
        )
        project, component = split_chunk(hit["content"])
        if project:
            print(f"   Proyecto: {preview(project)}")
        print(f"   {preview(component)}")
    if not body["results"]:
        print("   (sin resultados: ¿está ingerido el corpus? Prueba con --ingest)")
    print()


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--api-url", default=os.getenv("ESTIMATOR_API_URL", "http://localhost:8000")
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--ingest", action="store_true", help="Ingiere antes data/budgets_sample.json"
    )
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # la consola de Windows no usa UTF-8 por defecto
        sys.stdout.reconfigure(encoding="utf-8")

    client = client or httpx.Client(base_url=args.api_url.rstrip("/"), timeout=120)
    if args.ingest:
        ingest_corpus(client)
    for label, query in QUERIES:
        response = client.post("/search", json={"query": query, "k": args.k})
        response.raise_for_status()
        print_results(label, response.json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
