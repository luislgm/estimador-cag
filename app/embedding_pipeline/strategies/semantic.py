"""Semántica: corta donde cambia el tema.

Embebe las frases consecutivas de cada presupuesto y corta donde la distancia entre una
frase y la siguiente (1 - coseno) supera el percentil BREAKPOINT_PERCENTILE de las
distancias de ese documento: solo los cambios de tema más bruscos son fronteras.

El precio está en la ingesta: hay que embeber todas las frases del corpus antes de servir
una sola consulta (una pasada extra de embeddings). Se informa como coste extra.
"""

import math

from app.embedding_pipeline.chunker import (
    Chunker,
    budget_metadata,
    count_tokens,
    make_chunk,
    serialize_budget,
)
from app.embedding_pipeline.embedder import OpenAIEmbedder, cosine_similarity, estimate_cost_usd
from app.embedding_pipeline.schemas import Budget, Chunk
from app.embedding_pipeline.strategies.text import percentile, split_sentences

BREAKPOINT_PERCENTILE = 95


def semantic_groups(
    sentences: list[str], vectors: list[list[float]], pct: float = BREAKPOINT_PERCENTILE
) -> list[list[str]]:
    """Agrupa frases consecutivas y corta donde la distancia supera el percentil pct."""
    if len(sentences) < 2:
        return [sentences]
    distances = [1 - cosine_similarity(a, b) for a, b in zip(vectors, vectors[1:], strict=False)]
    threshold = percentile(distances, pct)
    groups, current = [], [sentences[0]]
    for sentence, distance in zip(sentences[1:], distances, strict=True):
        if distance > threshold:
            groups.append(current)
            current = []
        current.append(sentence)
    groups.append(current)
    return groups


class SemanticChunker(Chunker):
    name = "semantic"

    def __init__(self, embedder: OpenAIEmbedder, pct: float = BREAKPOINT_PERCENTILE):
        self.embedder = embedder
        self.pct = pct

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        documents = [split_sentences(serialize_budget(b)) for b in budgets]
        sentences = [s for doc in documents for s in doc]
        # Todas las frases del corpus en las mismas peticiones por lotes
        vectors = self.embedder.embed_texts(sentences)
        self.last_extra_api_calls = math.ceil(len(sentences) / self.embedder.batch_size)
        self.last_extra_cost_usd = estimate_cost_usd(sum(count_tokens(s) for s in sentences))

        chunks, start = [], 0
        for budget, doc in zip(budgets, documents, strict=True):
            groups = semantic_groups(doc, vectors[start : start + len(doc)], self.pct)
            start += len(doc)
            for i, group in enumerate(groups):
                chunks.append(
                    make_chunk(
                        f"{budget.budget_id}::sem{i}",
                        "\n".join(group),
                        budget_metadata(budget) | {"position": i},
                    )
                )
        return chunks
