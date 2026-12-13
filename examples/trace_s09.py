"""Trace del pre-work de la sesión 9: una transcripción cruda a través del RAG actual.

Reproduce todas las cifras de la sección 2 de arquitectura-actual.md. Es un script cliente:
no añade comportamiento al servicio (ni reformulación, ni reranking, ni generación).

Pasos:

  1. Embeber la transcripción completa con el mismo OpenAIEmbedder que usa la ingesta y
     mostrar dimensión, norma y primeras componentes. No hay endpoint que devuelva el vector.
  2a. POST /search con la transcripción completa (la API la rechaza: más de 2.000 caracteres).
  2b. POST /search con los primeros 2.000 caracteres (lo máximo que admite).
  2c. El vector del paso 1 directo contra el almacén, con la misma nearest_chunks que usa
      /search, más estadísticas de distancia y tres consultas de control.

Requisitos: el stack levantado (docker compose up -d), el corpus ingerido, OPENAI_API_KEY y
DATABASE_URL (la del .env). Uso, desde la raíz del repositorio:

    uv run python examples/trace_s09.py
    uv run python examples/trace_s09.py examples/transcripts/01_clear.txt

La URL de la API sale de ESTIMATOR_BASE_URL (por defecto http://localhost:8000). Si la API no
responde, los pasos 2a y 2b se saltan y el resto sigue.
"""

import asyncio
import math
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

import httpx
import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.embedding_pipeline.db import get_sessionmaker  # noqa: E402
from app.embedding_pipeline.embedder import OpenAIEmbedder  # noqa: E402
from app.embedding_pipeline.store import nearest_chunks  # noqa: E402

DEFAULT_TRANSCRIPT = Path(__file__).parent / "transcripts" / "02_ambiguous.txt"
BASE_URL = os.environ.get("ESTIMATOR_BASE_URL", "http://localhost:8000")
MAX_QUERY_CHARS = 2000  # límite de SearchRequest.query

CONTROLS = [
    (
        "Intencion destilada (EN)",
        "online store for gourmet food with loyalty points program, sales dashboard, "
        "card payments and order confirmation emails",
    ),
    (
        "Intencion destilada (ES)",
        "tienda online de productos gourmet con programa de puntos, panel de ventas, "
        "pago con tarjeta y correo de confirmacion de pedido",
    ),
    ("Control fuera de dominio", "quantum chemistry simulation of protein folding on GPU clusters"),
]


def component(content: str) -> str:
    """El nombre del componente dentro del texto del chunk estructural."""
    flat = " ".join(content.split())
    return flat.split("Component:")[1].split("Description:")[0].strip()


def show(rows, with_doc: bool = True) -> None:
    for r in rows:
        doc = f" doc={r.document_id} {r.meta.get('budget_id')}" if with_doc else ""
        print(f"{r.distance:.4f} chunk={r.id}{doc} | {component(r.content)}")


def step1(text: str) -> list[float]:
    tokens = len(tiktoken.get_encoding("cl100k_base").encode(text))
    vector = OpenAIEmbedder().embed_one(text)
    norm = math.sqrt(sum(x * x for x in vector))
    print("# Paso 1: embeber la transcripcion completa")
    print(f"chars={len(text)} tokens={tokens}")
    print(f"dimension={len(vector)} norm={norm:.6f}")
    print(f"first={vector[0]!r} last={vector[-1]!r}")
    print("first5=", [round(x, 5) for x in vector[:5]])
    return vector


def step2_http(text: str) -> None:
    print("\n# Paso 2a: POST /search con la transcripcion completa")
    try:
        response = httpx.post(f"{BASE_URL}/search", json={"query": text, "k": 5}, timeout=60)
    except httpx.HTTPError as e:
        print(f"(API no disponible en {BASE_URL}: {e}; se saltan los pasos 2a y 2b)")
        return
    print(f"HTTP {response.status_code}")
    if response.status_code != 200:
        detail = response.json().get("detail", [{}])
        print(detail[0].get("msg") if isinstance(detail, list) else detail)

    print(f"\n# Paso 2b: POST /search con los primeros {MAX_QUERY_CHARS} caracteres")
    response = httpx.post(
        f"{BASE_URL}/search", json={"query": text[:MAX_QUERY_CHARS], "k": 5}, timeout=60
    )
    print(f"HTTP {response.status_code}")
    response.raise_for_status()
    body = response.json()
    print(f"search_time_ms={body['search_time_ms']}")
    print("distance  chunk  doc  budget        component")
    for r in body["results"]:
        print(
            f"{r['distance']:.4f}    {r['chunk_id']:<6} {r['document_id']:<4} "
            f"{r['metadata']['budget_id']}  {component(r['content'])}"
        )


async def step2_store(vector: list[float], tokens_label: str) -> None:
    print("\n# Paso 2c: vector del paso 1 directo contra el almacen")
    async with get_sessionmaker()() as s:
        print(f"## Transcripcion completa ({tokens_label}), k=5")
        show(await nearest_chunks(s, vector, 5))
        ranked = await nearest_chunks(s, vector, 1000)
        d = [r.distance for r in ranked]
        q = statistics.quantiles(d, n=4, method="inclusive")
        print(
            f"\n## Distancias sobre los {len(d)} chunks: min={min(d):.4f} p25={q[0]:.4f} "
            f"mediana={statistics.median(d):.4f} max={max(d):.4f} (rango={max(d) - min(d):.4f})"
        )
        print(f"## Distancia del top-1 al top-5: {d[0]:.4f} -> {d[4]:.4f}")
        print(f"## Documentos en el top-10: {dict(Counter(r.document_id for r in ranked[:10]))}")
        embedder = OpenAIEmbedder()
        for label, query in CONTROLS:
            print(f"\n## {label}: {query!r}")
            show(await nearest_chunks(s, embedder.embed_one(query), 5), with_doc=False)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TRANSCRIPT
    text = path.read_text(encoding="utf-8")
    tokens = len(tiktoken.get_encoding("cl100k_base").encode(text))
    vector = step1(text)
    step2_http(text)
    asyncio.run(step2_store(vector, f"{tokens} tokens"))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
