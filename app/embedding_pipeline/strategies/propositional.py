"""Proposicional: un LLM descompone cada componente en proposiciones atómicas.

Cada proposición es un chunk: un hecho único y autocontenido ("The OAuth 2.0
authentication backend of the mobile banking API uses JWT-based sessions"). Es la idea de
Dense X Retrieval (Chen et al., 2023): unidades tan precisas que cada una responde a una
pregunta concreta. Se pide que repitan el nombre del componente y del proyecto en lugar de
usar pronombres, porque una proposición sin sujeto no se puede recuperar. Y que no conviertan
la cabecera en proposiciones: en la primera prueba, "The project is the Mobile banking API"
salía en todos los componentes y copaba el top-k de la consulta de OAuth con duplicados.

El precio: una llamada al LLM por componente durante la ingesta, y muchos chunks diminutos.
Salida tipada con structured outputs de OpenAI (el esquema Propositions).
"""

from typing import Any

from pydantic import BaseModel, Field

from app.embedding_pipeline.chunker import (
    Chunker,
    ChunkingError,
    component_metadata,
    make_chunk,
    render_component_text,
)
from app.embedding_pipeline.schemas import Budget, BudgetComponent, Chunk
from app.embedding_pipeline.strategies.llm import chat_client, llm_cost_usd, parallel_map

SYSTEM_PROMPT = (
    "You decompose a component of a historical software budget into atomic propositions.\n\n"
    "Rules:\n"
    "- Each proposition states exactly one fact (what is built, a technology, a constraint, "
    "the effort, the complexity).\n"
    "- Each proposition must be understandable on its own: name the component and the "
    'project instead of using pronouns such as "it" or "this".\n'
    "- The lines in square brackets (project, sector, year, main technology) are context: use "
    "them to name things, but do not write propositions that only restate them.\n"
    "- Use only facts present in the text. Do not add or infer anything.\n"
    "- Write in English, one short sentence per proposition."
)


class Propositions(BaseModel):
    propositions: list[str] = Field(description="Proposiciones atómicas y autocontenidas")


class PropositionalChunker(Chunker):
    name = "propositional"

    def __init__(self, client: Any, model: str):
        self.client = chat_client(client)
        self.model = model

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        items = [(budget, component) for budget in budgets for component in budget.components]
        results = parallel_map(self._propose, items)
        self.last_extra_api_calls = len(items)
        self.last_extra_cost_usd = sum(cost for _, cost in results)
        return [
            make_chunk(
                f"{budget.budget_id}::{component.component_id}::p{i}",
                proposition,
                component_metadata(budget, component) | {"proposition_index": i},
            )
            for (budget, component), (propositions, _) in zip(items, results, strict=True)
            for i, proposition in enumerate(propositions)
        ]

    def _propose(self, item: tuple[Budget, BudgetComponent]) -> tuple[list[str], float]:
        budget, component = item
        response = self.client.chat.completions.parse(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": render_component_text(budget, component)},
            ],
            response_format=Propositions,
        )
        parsed = response.choices[0].message.parsed
        propositions = [p.strip() for p in parsed.propositions if p.strip()] if parsed else []
        if not propositions:
            raise ChunkingError(
                f"el LLM no ha devuelto proposiciones para {budget.budget_id}::"
                f"{component.component_id}"
            )
        return propositions, llm_cost_usd(self.model, response.usage)
