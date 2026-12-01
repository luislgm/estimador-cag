"""Utilidades de texto compartidas por las estrategias: frases y percentiles (sin dependencias).

El troceo por frases es una expresión regular y no NLTK o spaCy: los textos del corpus son
descripciones técnicas en inglés con frases bien puntuadas, y así no hay que descargar
modelos en tiempo de ejecución (ni dentro del contenedor ni en el CI).
"""

import math
import re

# Fin de frase: . ! o ? seguidos de espacio y de algo que empieza frase. "OAuth 2.0" o
# "e.g. the" no cortan: tras el punto no hay espacio, o no viene una mayúscula.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(\"'])")


def split_sentences(text: str) -> list[str]:
    """Frases del texto. Cada línea es al menos una frase ("Complexity: high" también)."""
    return [
        sentence.strip()
        for line in text.splitlines()
        for sentence in _SENTENCE_END.split(line)
        if sentence.strip()
    ]


def percentile(values: list[float], pct: float) -> float:
    """Percentil con interpolación lineal (pct entre 0 y 100). Lista vacía: 0."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = pct / 100 * (len(ordered) - 1)
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)
