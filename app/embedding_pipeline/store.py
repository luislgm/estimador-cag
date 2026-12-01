"""Almacén vectorial en Postgres + pgvector: tablas documents y chunks, y sus consultas.

- documents: un presupuesto ingerido (source_path único, tipo, metadata del presupuesto).
- chunks: sus chunks, cada uno con su texto, su embedding vector(1536) y su metadata. Con
  ON DELETE CASCADE, borrar un documento borra sus chunks.

Los modelos tienen su propia base declarativa (VectorBase), separada de la de la ingesta
(app/persistence.py): estas tablas usan tipos que solo existen en Postgres (JSONB, vector) y
la ingesta se prueba con SQLite. El esquema lo crea la migración 0002 de Alembic.

Sin índice vectorial a propósito: la búsqueda es un sequential scan, la línea base con la
que medir después el efecto de un índice HNSW.
"""

from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger, DateTime, ForeignKey, Index, String, Text, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.embedding_pipeline.embedder import EMBEDDING_DIMENSIONS
from app.embedding_pipeline.schemas import EmbeddedChunk


class VectorBase(DeclarativeBase):
    pass


class Document(VectorBase):
    __tablename__ = "documents"
    __table_args__ = (Index("ix_documents_source_path", "source_path", unique=True),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source_path: Mapped[str] = mapped_column(Text)
    document_type: Mapped[str] = mapped_column(String(50))
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    # "metadata" está reservado en los modelos declarativos: el atributo se llama meta
    meta: Mapped[dict[str, Any]] = mapped_column("metadata", JSONB, server_default="{}")

    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class Chunk(VectorBase):
    __tablename__ = "chunks"
    __table_args__ = (
        Index("ix_chunks_document_id", "document_id"),
        Index("ix_chunks_chunk_type", "chunk_type"),
        Index("ix_chunks_metadata_gin", "metadata", postgresql_using="gin"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    document_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="CASCADE")
    )
    chunk_type: Mapped[str] = mapped_column(String(50))
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIMENSIONS))
    meta: Mapped[dict[str, Any]] = mapped_column("metadata", JSONB, server_default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    document: Mapped[Document] = relationship(back_populates="chunks")


async def find_document_id(session: AsyncSession, source_path: str) -> int | None:
    return await session.scalar(select(Document.id).where(Document.source_path == source_path))


async def save_document(
    session: AsyncSession,
    *,
    source_path: str,
    document_type: str,
    metadata: dict[str, Any],
    chunk_type: str,
    chunks: list[EmbeddedChunk],
) -> int:
    """Inserta el documento y todos sus chunks, y confirma: todo o nada."""
    document = Document(source_path=source_path, document_type=document_type, meta=metadata)
    session.add(document)
    await session.flush()  # para tener document.id
    session.add_all(
        Chunk(
            document_id=document.id,
            chunk_type=chunk_type,
            content=chunk.text,
            embedding=chunk.embedding,
            meta=chunk.metadata,
        )
        for chunk in chunks
    )
    await session.commit()
    return document.id


async def nearest_chunks(session: AsyncSession, query_vector: list[float], k: int) -> list[Any]:
    """Los k chunks más cercanos por distancia coseno (operador <=> de pgvector)."""
    distance = Chunk.embedding.cosine_distance(query_vector)
    stmt = (
        select(
            Chunk.id,
            Chunk.document_id,
            Chunk.chunk_type,
            Chunk.content,
            Chunk.meta,
            distance.label("distance"),
        )
        .where(Chunk.embedding.is_not(None))
        .order_by(distance)
        .limit(k)
    )
    return list((await session.execute(stmt)).all())
