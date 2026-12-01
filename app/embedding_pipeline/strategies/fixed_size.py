"""Tamaño fijo: la línea base degenerada.

Desliza una ventana de CHUNK_SIZE_TOKENS tokens, con OVERLAP_TOKENS de solape, sobre el
presupuesto entero serializado. No respeta ninguna frontera natural (frase, componente,
estructura): las ventanas cortan por la mitad de una frase o mezclan el final de un
componente con el principio del siguiente. Es el suelo con el que comparar el resto.
"""

from app.embedding_pipeline.chunker import (
    Chunker,
    budget_metadata,
    make_chunk,
    serialize_budget,
    token_encoding,
)
from app.embedding_pipeline.schemas import Budget, Chunk

CHUNK_SIZE_TOKENS = 128
OVERLAP_TOKENS = 16


class FixedSizeChunker(Chunker):
    name = "fixed_size"

    def __init__(self, size: int = CHUNK_SIZE_TOKENS, overlap: int = OVERLAP_TOKENS):
        if not 0 <= overlap < size:
            raise ValueError("el solape tiene que ser menor que el tamaño de la ventana")
        self.size = size
        self.overlap = overlap

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        chunks = []
        for budget in budgets:
            for i, text in enumerate(self._windows(serialize_budget(budget))):
                chunks.append(
                    make_chunk(
                        f"{budget.budget_id}::w{i}",
                        text,
                        budget_metadata(budget) | {"position": i},
                    )
                )
        return chunks

    def _windows(self, text: str) -> list[str]:
        encoding = token_encoding()
        tokens = encoding.encode(text)
        windows, start = [], 0
        while True:
            windows.append(encoding.decode(tokens[start : start + self.size]))
            if start + self.size >= len(tokens):
                return windows
            start += self.size - self.overlap
