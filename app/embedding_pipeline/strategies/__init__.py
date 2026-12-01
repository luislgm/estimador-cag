"""Estrategias de chunking para comparar con el chunker estructural.

| Estrategia            | Unidad                                  | Llama a la API al trocear |
|-----------------------|-----------------------------------------|---------------------------|
| structural            | un componente con la cabecera del padre | no                        |
| fixed_size            | ventana fija de tokens con solape       | no                        |
| recursive             | párrafo, línea, frase o palabra         | no                        |
| sentence_window       | una frase (+ ventana en metadata)       | no                        |
| hierarchical          | presupuesto (padre) + componentes       | no                        |
| semantic              | frases hasta un cambio de tema          | embeddings                |
| propositional         | un hecho atómico                        | LLM, una por componente   |
| contextual_retrieval  | componente + contexto escrito por LLM   | LLM, una por componente   |
"""

from app.config import get_settings
from app.embedding_pipeline.chunker import Chunker, JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.schemas import StrategyName
from app.embedding_pipeline.strategies.contextual_retrieval import ContextualRetrievalChunker
from app.embedding_pipeline.strategies.fixed_size import FixedSizeChunker
from app.embedding_pipeline.strategies.hierarchical import HierarchicalChunker
from app.embedding_pipeline.strategies.propositional import PropositionalChunker
from app.embedding_pipeline.strategies.recursive import RecursiveChunker
from app.embedding_pipeline.strategies.semantic import SemanticChunker
from app.embedding_pipeline.strategies.sentence_window import SentenceWindowChunker


def build_chunker(name: StrategyName, embedder: OpenAIEmbedder) -> Chunker:
    """Una instancia nueva de la estrategia (guardan el coste de su última ejecución)."""
    settings = get_settings()
    match name:
        case "structural":
            return JSONStructuralChunker()
        case "fixed_size":
            return FixedSizeChunker()
        case "recursive":
            return RecursiveChunker()
        case "sentence_window":
            return SentenceWindowChunker()
        case "hierarchical":
            return HierarchicalChunker()
        case "semantic":
            return SemanticChunker(embedder)
        case "propositional":
            return PropositionalChunker(embedder.client, settings.propositional_chunker_model)
        case "contextual_retrieval":
            return ContextualRetrievalChunker(embedder.client, settings.contextual_chunker_model)
    raise ValueError(f"estrategia desconocida: {name}")
