"""Página de Streamlit para comparar estrategias de chunking (POST /embeddings/compare).

Envía los presupuestos de data/budgets_sample.json a la API con las estrategias y consultas
elegidas, y muestra las estadísticas del corpus y el top-k de cada estrategia por consulta.
Como el resto del cliente, solo habla con la API (ESTIMATOR_API_URL).
"""

import json
import os
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("ESTIMATOR_API_URL", "http://127.0.0.1:8000").rstrip("/")
COMPARE_URL = f"{API_URL}/embeddings/compare"
DATA = Path(__file__).resolve().parent.parent / "data"
FREE = ["structural", "fixed_size", "recursive", "sentence_window", "hierarchical"]
PAID = ["semantic", "propositional", "contextual_retrieval"]
STAT_COLUMNS = {
    "strategy": "Estrategia",
    "chunks": "Chunks",
    "tokens_min": "Mín",
    "tokens_p50": "p50",
    "tokens_p95": "p95",
    "tokens_max": "Máx",
    "orphan_chunks": "Huérfanos (<20)",
    "obese_chunks": "Obesos (>800)",
    "ingestion_api_calls": "Llamadas al trocear",
    "ingestion_cost_usd": "Coste al trocear ($)",
    "embedding_cost_usd": "Coste de embeber ($)",
    "chunking_seconds": "Segundos",
}


def error_detail(response: httpx.Response) -> str:
    try:
        return str(response.json().get("detail"))
    except ValueError:
        return response.text


st.set_page_config(page_title="Chunking · Estimador CAG", page_icon="🧩", layout="wide")
st.title("🧩 Comparar estrategias de chunking")
st.caption(
    "Los mismos presupuestos troceados de varias formas: cuántos chunks salen, de qué tamaño, "
    "cuánto cuesta y qué recupera cada estrategia para unas consultas."
)

budgets = json.loads((DATA / "budgets_sample.json").read_text("utf-8"))
default_queries = json.loads((DATA / "test_queries.json").read_text("utf-8"))
st.markdown(
    f"**Corpus:** {len(budgets)} presupuestos y "
    f"{sum(len(b['components']) for b in budgets)} componentes de `data/budgets_sample.json`."
)

with st.form("compare"):
    strategies = st.multiselect(
        "Estrategias",
        FREE + PAID,
        default=FREE,
        help="semantic, propositional y contextual_retrieval llaman a OpenAI al trocear: "
        "cuestan dinero (céntimos) y tardan hasta un minuto.",
    )
    queries_text = st.text_area("Consultas (una por línea)", "\n".join(default_queries), height=150)
    top_k = st.slider("Top-k", 1, 10, 3)
    submitted = st.form_submit_button("Comparar", type="primary")

if submitted:
    queries = [q.strip() for q in queries_text.splitlines() if q.strip()]
    if not strategies:
        st.warning("Elige al menos una estrategia.")
    else:
        payload = {"budgets": budgets, "strategies": strategies, "queries": queries, "top_k": top_k}
        with st.spinner("Troceando y embebiendo…"):
            try:
                response = httpx.post(COMPARE_URL, json=payload, timeout=600)
            except httpx.HTTPError as e:
                response = None
                st.error(f"No se puede conectar con la API en {API_URL}: {e}")
        if response is not None and response.status_code != 200:
            st.error(f"La API ha devuelto {response.status_code}: {error_detail(response)}")
        elif response is not None:
            st.session_state.comparison = response.json()

comparison = st.session_state.get("comparison")
if comparison:
    st.subheader("Estadísticas del corpus")
    stats = pd.DataFrame(comparison["stats"]).rename(columns=STAT_COLUMNS)
    st.dataframe(stats, hide_index=True, width="stretch")
    total = stats["Coste al trocear ($)"].sum() + stats["Coste de embeber ($)"].sum()
    st.caption(f"Coste total de la comparación: {total:.6f} $ (sin contar las consultas).")

    st.subheader("Top-k por consulta")
    for query in dict.fromkeys(r["query"] for r in comparison["results"]):
        with st.expander(query, expanded=True):
            rows = [
                {
                    "Estrategia": result["strategy"],
                    "#": rank,
                    "Chunk": hit["chunk_id"],
                    "Similitud": hit["similarity"],
                    "Texto": hit["preview"],
                }
                for result in comparison["results"]
                if result["query"] == query
                for rank, hit in enumerate(result["top"], start=1)
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Una similitud más alta no implica un chunk más útil: las unidades cortas se parecen "
        "más a una consulta corta. Ver app/embedding_pipeline/COMPARISON_REPORT.md."
    )
