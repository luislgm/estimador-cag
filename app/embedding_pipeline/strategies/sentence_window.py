"""Ventana de frases: se indexa la frase, se devuelve la ventana.

Cada frase de cada componente es un chunk (unidad pequeña y precisa: buen recall), y lleva
en metadata["window_text"] las WINDOW_SIZE frases de alrededor por cada lado. Se embebe la
frase sola; al recuperar, lo que se pasaría al LLM es la ventana, para que vea el contexto.
La unidad que se indexa y la que se devuelve son distintas a propósito.

El precio: frases como "Complexity: high" quedan como chunks huérfanos sin significado.
"""

from app.embedding_pipeline.chunker import Chunker, component_metadata, make_chunk, render_component
from app.embedding_pipeline.schemas import Budget, Chunk
from app.embedding_pipeline.strategies.text import split_sentences

WINDOW_SIZE = 2


class SentenceWindowChunker(Chunker):
    name = "sentence_window"

    def __init__(self, window: int = WINDOW_SIZE):
        self.window = window

    def chunk(self, budgets: list[Budget]) -> list[Chunk]:
        chunks = []
        for budget in budgets:
            for component in budget.components:
                sentences = split_sentences(render_component(component))
                for i, sentence in enumerate(sentences):
                    window = sentences[max(0, i - self.window) : i + self.window + 1]
                    chunks.append(
                        make_chunk(
                            f"{budget.budget_id}::{component.component_id}::s{i}",
                            sentence,
                            component_metadata(budget, component)
                            | {"sentence_index": i, "window_text": " ".join(window)},
                        )
                    )
        return chunks
