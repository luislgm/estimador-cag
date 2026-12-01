"""Conexión async (SQLAlchemy 2 + asyncpg) al almacén vectorial.

DATABASE_URL es la misma que usa la ingesta (postgresql+psycopg://..., síncrona). Aquí se
cambia el driver por asyncpg: los endpoints del almacén vectorial son async y no deben
bloquear el bucle de eventos mientras esperan a la base de datos.
"""

from collections.abc import AsyncIterator
from functools import lru_cache

from fastapi import HTTPException
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings


class VectorStoreNotConfigured(Exception):
    """Falta DATABASE_URL o no es de Postgres."""


def async_database_url(url: str | None) -> str:
    """La URL de Postgres con el driver asyncpg (sea cual sea el driver de origen)."""
    if not url:
        raise VectorStoreNotConfigured("el almacén vectorial necesita DATABASE_URL")
    parsed = make_url(url)
    if parsed.get_backend_name() != "postgresql":
        raise VectorStoreNotConfigured("el almacén vectorial necesita Postgres con pgvector")
    return parsed.set(drivername="postgresql+asyncpg").render_as_string(hide_password=False)


@lru_cache
def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    engine = create_async_engine(
        async_database_url(get_settings().database_url), pool_pre_ping=True
    )
    return async_sessionmaker(engine, expire_on_commit=False)


async def get_session() -> AsyncIterator[AsyncSession]:
    """Dependencia de FastAPI: una sesión por petición (503 si no hay base de datos)."""
    try:
        sessions = get_sessionmaker()
    except VectorStoreNotConfigured as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    async with sessions() as session:
        yield session
