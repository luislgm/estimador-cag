"""Chunking de presupuestos JSON: la interfaz común y el chunker estructural.

`Chunker` es el contrato de todas las estrategias (las de comparación están en
`strategies/`): presupuestos de entrada, chunks de salida. Las que llaman a una API durante
la ingesta (semántica, proposicional, contextual) dejan en `last_extra_api_calls` y
`last_extra_cost_usd` lo que han gastado, para que el comparador lo pueda informar.

`JSONStructuralChunker` es la estrategia de referencia: un componente = un chunk. No parte
por tamaño ni solapa: confía en la estructura del documento. Un componente es una unidad con
sentido propio (qué se hace, con qué tecnologías, cuántas horas), y es justo lo que querremos
recuperar al estimar un proyecto parecido.

El texto de cada chunk empieza con el contexto del presupuesto padre (contextual chunk
header): sin él, un componente "Authentication backend" perdería a qué proyecto, sector y
año pertenece, y dos componentes iguales de proyectos muy distintos serían indistinguibles.

Los campos filtrables (sector, tecnología, año, complejidad, horas) van en metadata y no se
embeben: sirven para filtrar en la búsqueda, no para medir parecido semántico.
"""

from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Any

import tiktoken

from app.embedding_pipeline.schemas import Budget, BudgetComponent, Chunk

EMBEDDING_MODEL = "text-embedding-3-small"

HEADER_TEMPLATE = """[Project: {project_summary}]
[Client sector: {sector} | Year: {year} | Main tech: {main_technology}]"""

COMPONENT_TEMPLATE = """Component: {name}
Description: {description}
Tech stack: {tech_stack}
Complexity: {complexity}
Estimated hours: {hours}"""

CHUNK_TEMPLATE = HEADER_TEMPLATE + "\n\n" + COMPONENT_TEMPLATE


@lru_cache
def token_encoding() -> tiktoken.Encoding:
    return tiktoken.encoding_for_model(EMBEDDING_MODEL)


def count_tokens(text: str) -> int:
    return len(token_encoding().encode(text))


def render_header(budget: Budget) -> str:
    return HEADER_TEMPLATE.format(
        project_summary=budget.project_summary,
        sector=budget.client_metadata.sector,
        year=budget.year,
        main_technology=budget.main_technology,
    )


def render_component(component: BudgetComponent) -> str:
    return COMPONENT_TEMPLATE.format(
        name=component.name,
        description=component.description,
        tech_stack=", ".join(component.tech_stack),
        complexity=component.complexity,
        hours=component.estimated_hours,
    )


def render_component_text(budget: Budget, component: BudgetComponent) -> str:
    """El texto del chunk estructural: cabecera del presupuesto + componente."""
    return render_header(budget) + "\n\n" + render_component(component)


def serialize_budget(budget: Budget) -> str:
    """El presupuesto entero como un documento de texto, con los componentes en párrafos.

    Es la entrada de las estrategias que no conocen la estructura (tamaño fijo, recursiva,
    semántica) y el documento padre de la jerárquica y la contextual.
    """
    components = "\n\n".join(render_component(c) for c in budget.components)
    return (
        f"{render_header(budget)}\n"
        f"Total estimated hours: {budget.total_estimated_hours}\n\n{components}"
    )


def budget_metadata(budget: Budget) -> dict[str, Any]:
    return {
        "budget_id": budget.budget_id,
        "client_sector": budget.client_metadata.sector,
        "main_technology": budget.main_technology,
        "year": budget.year,
    }


def component_metadata(budget: Budget, component: BudgetComponent) -> dict[str, Any]:
    return {
        "budget_id": budget.budget_id,
        "component_id": component.component_id,
        "client_sector": budget.client_metadata.sector,
        "main_technology": budget.main_technology,
        "year": budget.year,
        "complexity": component.complexity,
        "estimated_hours": component.estimated_hours,
        "tech_stack": list(component.tech_stack),
    }


def make_chunk(chunk_id: str, text: str, metadata: dict[str, Any]) -> Chunk:
    return Chunk(chunk_id=chunk_id, text=text, metadata=metadata, token_count=count_tokens(text))


class ChunkingError(RuntimeError):
    """Una estrategia no ha podido trocear (p. ej., el LLM no ha devuelto lo esperado)."""


class Chunker(ABC):
    """Una estrategia de chunking: presupuestos de entrada, chunks de salida."""

    name: str
    last_extra_api_calls: int = 0
    last_extra_cost_usd: float = 0.0

    @abstractmethod
    def chunk(self, budgets: list[Budget]) -> list[Chunk]: ...


class JSONStructuralChunker(Chunker):
    name = "structural"

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        return [
            make_chunk(
                f"{budget.budget_id}::{component.component_id}",
                render_component_text(budget, component),
                component_metadata(budget, component),
            )
            for budget in budgets
            for component in budget.components
        ]
