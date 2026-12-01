"""Lo común a las estrategias que llaman a un LLM durante la ingesta (proposicional y
contextual): una llamada por componente, en paralelo, y el coste de cada una.

Usan el mismo cliente de OpenAI que el embedder (una sola clave), con los reintentos del SDK
activados: con decenas de llamadas en paralelo, algún 429 es esperable y no debe tumbar la
comparación entera.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

import litellm
import openai
import structlog

log = structlog.get_logger(module=__name__)

MAX_WORKERS = 8
LLM_MAX_RETRIES = 3

T = TypeVar("T")
R = TypeVar("R")


def chat_client(client: Any) -> openai.OpenAI:
    """El cliente del embedder (creado sin reintentos) con los reintentos del SDK activados."""
    return client.with_options(max_retries=LLM_MAX_RETRIES)


def parallel_map(fn: Callable[[T], R], items: list[T], workers: int = MAX_WORKERS) -> list[R]:
    """fn sobre cada elemento en un pool de hilos; resultados en el orden de entrada."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


def llm_cost_usd(model: str, usage: Any) -> float:
    """Coste de una llamada según la tabla de precios de LiteLLM (0 si no conoce el modelo)."""
    try:
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
        )
    except Exception:  # noqa: BLE001 — modelo sin precio en la tabla
        log.warning("llm_cost_unknown", model=model)
        return 0.0
    return prompt_cost + completion_cost
