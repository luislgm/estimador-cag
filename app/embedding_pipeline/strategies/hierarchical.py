"""Jerárquica (padre-hijo): dos niveles indexados a la vez.

Hijos: los componentes, igual que el chunker estructural (pequeños y específicos: buen
recall). Padre: el presupuesto entero serializado (grande, con todo el contexto: lo que se
querría pasar al LLM). Cada hijo lleva metadata["parent_chunk_id"]; el retriever de la
sesión 8 decidirá qué nivel devolver para cada consulta.
"""

from app.embedding_pipeline.chunker import (
    Chunker,
    JSONStructuralChunker,
    budget_metadata,
    make_chunk,
    serialize_budget,
)
from app.embedding_pipeline.schemas import Budget, Chunk


class HierarchicalChunker(Chunker):
    name = "hierarchical"

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        chunks = []
        for budget in budgets:
            parent_id = f"{budget.budget_id}::parent"
            metadata = budget_metadata(budget) | {"level": "parent"}
            chunks.append(make_chunk(parent_id, serialize_budget(budget), metadata))
            for child in JSONStructuralChunker().chunk([budget]):
                child.metadata |= {"level": "child", "parent_chunk_id": parent_id}
                chunks.append(child)
        return chunks
