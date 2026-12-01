"""Contextual Retrieval (la técnica de Anthropic, 2024).

A cada chunk estructural se le antepone un párrafo corto, escrito por un LLM, que lo sitúa
dentro de su presupuesto padre ("This component is the authentication layer that the PSD2
connectors and the transaction ledger of FintechCorp's mobile banking API depend on").
Anthropic informa de un 35% menos de fallos de recuperación con los embeddings contextuales
(49% sumando BM25 contextual y 67% añadiendo reranking).

Por cada componente se envía el presupuesto entero más el componente. El documento padre va
al principio del mensaje, idéntico en todas las llamadas del mismo presupuesto, para que la
caché de prompts lo reutilice. Con OpenAI la caché es automática pero solo a partir de 1.024
tokens de prefijo, así que en este corpus solo la aprovecha el presupuesto monolito; con
Claude se marcaría el documento con cache_control. El coste se calcula sin descontar la
caché: es una cota superior.
"""

from typing import Any

from app.embedding_pipeline.chunker import (
    Chunker,
    ChunkingError,
    component_metadata,
    make_chunk,
    render_component_text,
    serialize_budget,
)
from app.embedding_pipeline.schemas import Budget, BudgetComponent, Chunk
from app.embedding_pipeline.strategies.llm import chat_client, llm_cost_usd, parallel_map

# El prompt del artículo de Anthropic, con el documento delante del chunk
DOCUMENT_TEMPLATE = "<document>\n{document}\n</document>"
CHUNK_PROMPT = (
    "Here is the chunk we want to situate within the whole document\n"
    "<chunk>\n{chunk}\n</chunk>\n"
    "Please give a short succinct context to situate this chunk within the overall document "
    "for the purposes of improving search retrieval of the chunk. Answer only with the "
    "succinct context and nothing else."
)

MAX_CONTEXT_TOKENS = 150


class ContextualRetrievalChunker(Chunker):
    name = "contextual_retrieval"

    def __init__(self, client: Any, model: str):
        self.client = chat_client(client)
        self.model = model

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        items = [(budget, component) for budget in budgets for component in budget.components]
        results = parallel_map(self._situate, items)
        self.last_extra_api_calls = len(items)
        self.last_extra_cost_usd = sum(cost for _, cost in results)
        return [
            make_chunk(
                f"{budget.budget_id}::{component.component_id}",
                f"{context}\n\n{render_component_text(budget, component)}",
                component_metadata(budget, component) | {"context": context},
            )
            for (budget, component), (context, _) in zip(items, results, strict=True)
        ]

    def _situate(self, item: tuple[Budget, BudgetComponent]) -> tuple[str, float]:
        budget, component = item
        document = DOCUMENT_TEMPLATE.format(document=serialize_budget(budget))
        chunk = CHUNK_PROMPT.format(chunk=render_component_text(budget, component))
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": f"{document}\n\n{chunk}"}],
            max_tokens=MAX_CONTEXT_TOKENS,
            temperature=0,
        )
        context = (response.choices[0].message.content or "").strip()
        if not context:
            raise ChunkingError(
                f"el LLM no ha devuelto contexto para {budget.budget_id}::{component.component_id}"
            )
        return context, llm_cost_usd(self.model, response.usage)
