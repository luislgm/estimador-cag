"""Recursiva: el valor por defecto razonable.

Parte el presupuesto serializado por una jerarquía de separadores naturales (párrafo, línea,
frase, palabra) y solo baja a uno más fino cuando un trozo sigue siendo demasiado grande.
Después junta los trozos vecinos mientras quepan en CHUNK_SIZE_TOKENS. Es la idea del
RecursiveCharacterTextSplitter de LangChain, medida en tokens y sin solape.

Los separadores se quedan pegados a su trozo, así que juntar trozos es concatenarlos: el
texto de los chunks es exactamente el del documento.
"""

from app.embedding_pipeline.chunker import (
    Chunker,
    budget_metadata,
    count_tokens,
    make_chunk,
    serialize_budget,
    token_encoding,
)
from app.embedding_pipeline.schemas import Budget, Chunk

CHUNK_SIZE_TOKENS = 128
# De más grueso a más fino: línea en blanco, línea, fin de frase, espacio
SEPARATORS = ("\n\n", "\n", ". ", " ")


def split_recursive(
    text: str, max_tokens: int, separators: tuple[str, ...] = SEPARATORS
) -> list[str]:
    if count_tokens(text) <= max_tokens:
        return [text]
    for i, separator in enumerate(separators):
        if separator in text:
            parts = text.split(separator)
            parts = [p + separator for p in parts[:-1]] + [parts[-1]]
            finer = separators[i + 1 :]
            pieces = [piece for part in parts for piece in split_recursive(part, max_tokens, finer)]
            return _merge(pieces, max_tokens)
    # Sin separadores: último recurso, corte por tokens
    encoding = token_encoding()
    tokens = encoding.encode(text)
    return [encoding.decode(tokens[i : i + max_tokens]) for i in range(0, len(tokens), max_tokens)]


def _merge(pieces: list[str], max_tokens: int) -> list[str]:
    merged, current = [], ""
    for piece in pieces:
        if current and count_tokens(current + piece) > max_tokens:
            merged.append(current)
            current = piece
        else:
            current += piece
    if current:
        merged.append(current)
    return merged


class RecursiveChunker(Chunker):
    name = "recursive"

    def __init__(self, size: int = CHUNK_SIZE_TOKENS):
        self.size = size

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        chunks = []
        for budget in budgets:
            pieces = [p.strip() for p in split_recursive(serialize_budget(budget), self.size)]
            for i, text in enumerate(p for p in pieces if p):
                chunks.append(
                    make_chunk(
                        f"{budget.budget_id}::r{i}",
                        text,
                        budget_metadata(budget) | {"position": i},
                    )
                )
        return chunks
