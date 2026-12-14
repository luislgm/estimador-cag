# Sesión 10: búsqueda híbrida y reranking, medidos

La búsqueda híbrida sube la precisión@5 de 0,88 a 0,92 por 11 ms más. El reranking deja la precisión igual que la híbrida y multiplica la latencia por 20–200. Para este proyecto elegiría **B: híbrida sin reranking**, con el reranking disponible por configuración para cuando el corpus crezca.

Medido el 14 de diciembre de 2026 sobre el almacén local: 16 presupuestos, 54 chunks estructurales, 5 consultas del golden set (`evals/golden_retrieval.json`), k=5, RRF con k=60. Reranker `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` en CPU (portátil Windows, sin GPU).

```bash
uv run --extra rerank python scripts/eval_retrieval_s10.py --output evals/RETRIEVAL_S10.md
uv run --extra rerank python scripts/eval_retrieval_s10.py --configs C D --recall-k 20 \
  --output evals/RETRIEVAL_S10_recall20.md
```

## Tabla comparativa

| Config | Búsqueda | Reranking | Precisión@5 | Hit@1 | Latencia p50 (ms) | Latencia p95 (ms) |
|---|---|---|---:|---:|---:|---:|
| A | Vectorial | No | 0,88 | 5/5 | 51 | 55 |
| B | Híbrida (RRF) | No | **0,92** | 5/5 | 62 | 67 |
| C | Vectorial | Sí (top-50 → top-5) | 0,92 | 5/5 | 10 936 | 14 366 |
| D | Híbrida (RRF) | Sí (top-50 → top-5) | 0,92 | 5/5 | 11 501 | 12 286 |
| C' | Vectorial | Sí (top-20 → top-5) | 0,92 | 5/5 | 1 379 | 6 363 |
| D' | Híbrida (RRF) | Sí (top-20 → top-5) | 0,92 | 5/5 | 3 458 | 6 032 |

- **Precisión@5:** proporción de los 5 chunks devueltos cuyo `budget_id` está anotado como relevante, media de las 5 consultas. **Hit@1:** si el primer resultado es relevante.
- **Latencia:** solo la recuperación (ramas de base de datos, fusión y reranking), mediana y p95 de 25 ejecuciones por configuración (5 por consulta, tras una de calentamiento). El embedding de la consulta (OpenAI, unos 200–800 ms) es el mismo en las cuatro configuraciones y se mide aparte. La carga del modelo de reranking (unos 45 s) se paga una vez por proceso y tampoco se cuenta.
- C' y D' son una medición extra con recall de 20 candidatos, para ver cuánto cuesta el reranking con una ventana más estrecha.

## Qué pasa en cada consulta

| Consulta | A | B | C | D | Qué cambia |
|---|---:|---:|---:|---:|---|
| q1 tienda gourmet | 1,0 | 1,0 | 0,8 | 0,8 | El reranker mete un chunk de BUD-2024-016 (descomposición de un core bancario) en 5.º lugar. Con recall 20, C mete BUD-2024-008 (devoluciones de moda). |
| q2 app de banca | 0,8 | 1,0 | 1,0 | 1,0 | A trae en 5.º lugar BUD-2024-003, la pasarela de pagos: el caso del enunciado, «similar» pero inútil. La rama léxica («PSD2», «ledger», «banking») lo cambia por BUD-2024-016. |
| q3 telemedicina | 0,8 | 0,8 | 0,8 | 0,8 | Ninguna configuración recupera BUD-2024-010 (monitorización remota); todas ponen BUD-2024-012 (ensayos clínicos) en 5.º lugar. |
| q4 mantenimiento predictivo | 0,8 | 0,8 | 1,0 | 1,0 | El reranker cambia BUD-2024-014 (almacén) por un segundo componente de BUD-2024-015 (red eléctrica). |
| q5 logística de almacén | 1,0 | 1,0 | 1,0 | 1,0 | Todas aciertan; el reranker pone primero la optimización de rutas (007) en vez del almacén (014). |

El detalle (top-5 de cada configuración) está en [`RETRIEVAL_S10.md`](RETRIEVAL_S10.md) y [`RETRIEVAL_S10_recall20.md`](RETRIEVAL_S10_recall20.md).

## Conclusiones

**Usaría B, búsqueda híbrida sin reranking.** Es la que mejor relación tiene: +0,04 de precisión (un chunk de cada 25) por 11 ms, y ese chunk es justo el fallo que describe el enunciado. En q2, la vectorial devuelve la pasarela de pagos para una app de banca, y la rama léxica la sustituye por el presupuesto con *ledger* bancario, porque «PSD2» y «ledger» son términos exactos que el embedding diluye.

**El reranking no compensa en este caso.** Iguala a B en precisión (0,92), y lo hace ganando en q4 y perdiendo en q1. Cuesta entre 1,4 y 11 s por consulta en CPU, 20–200 veces la latencia de B, con una p95 de más de 6 s incluso con recall 20. La latencia por sí sola no lo descartaría: una estimación ya tarda 7–25 s en el LLM (prueba de carga de la sesión 6) y no es una búsqueda interactiva. Lo descarta que **no gana nada**. Hay un motivo estructural: con 54 chunks, recuperar 50 es recuperar el 93 % del corpus, y el patrón recall-then-rerank se convierte en «reordenar todo». La primera fase ya filtra poco y el cross-encoder se equivoca a veces (q1). Con la recuperación tan cerca del techo (0,88 en A), apenas queda margen que mejorar. Lo dejo implementado y desactivado (`RERANK_ENABLED=false`), para volver a medirlo cuando haya cientos de presupuestos y un golden set más difícil.

## Límites de la medición

- **Muestra pequeña.** Con 5 consultas y k=5, cada chunk vale 0,04 de precisión media: la diferencia entre A y B es un único chunk. Sirve para ver el orden de magnitud, no para afirmar que B es mejor con significación.
- **El golden set lo anotó una sola persona.** La relevancia es por presupuesto: un chunk cuenta como relevante si su `budget_id` está en la lista. El motivo de cada anotación está en `notes`. q3 es discutible: si BUD-2024-010 no se considera relevante, el techo de esa consulta baja.
- **Relevancia por presupuesto, no por componente.** Cuatro chunks del mismo presupuesto cuentan como cuatro aciertos. Es el problema de diversidad del diagnóstico de la sesión 9, y esta métrica no lo penaliza.
- **La rama léxica no es BM25.** `ts_rank_cd` no tiene IDF: una palabra que sale en todos los chunks pesa lo mismo que «PSD2». Con un corpus mayor convendría BM25 real (por ejemplo, la extensión `pg_search`).
- **Latencia de un portátil sin GPU,** con mucha variación (en C', la p50 es 1,4 s y la p95, 6,4 s). En GPU, o con un cross-encoder más pequeño (MiniLM-L6, solo inglés), bajaría mucho; habría que volver a medir la precisión.

## Decisiones de implementación

- **Configuración `english` del text search,** aunque el enunciado dice que los presupuestos están en español. En este repositorio los chunks están en inglés: el chunker estructural renderiza los campos del JSON, que están en inglés. Con `spanish`, palabras inglesas como «payments» se lematizarían mal. Las consultas del golden set están en inglés, como las produciría la etapa de reformulación propuesta en la sesión 9 (fallo 5).
- **Columna generada `content_tsv` (`GENERATED ALWAYS … STORED`) con índice GIN,** en la migración 0003. Postgres la recalcula al insertar o modificar `content`, así que no hay trigger que mantener.
- **Consulta léxica con OR, no AND.** `plainto_tsquery` une las palabras con AND, y una descripción de proyecto de 20 palabras no la contiene entera ningún chunk. Se cambian los `&` por `|`, y `ts_rank_cd` ordena por cuántas palabras comparte el chunk y lo juntas que aparecen.
- **RRF con k=60** (el valor del artículo original), configurable con `RRF_K`. Fusiona posiciones, no puntuaciones: una distancia coseno y un `ts_rank_cd` no están en la misma escala.
- **Las cuatro configuraciones se activan sin tocar código:** por petición (`mode` y `rerank` en `POST /search`) o por configuración (`SEARCH_MODE`, `RERANK_ENABLED`, `SEARCH_RECALL_K`). El script de evaluación llama a la misma función `retrieve` que el endpoint.
- **`hnsw.ef_search` sube con el recall.** Con el índice HNSW del directo de la sesión 8, un escaneo devuelve como máximo `ef_search` filas (40 por defecto): un top-50 volvería con 40 sin avisar. `nearest_chunks` sube el valor solo para esa transacción cuando pide más de 40.
- **Reranker como dependencia opcional** (`uv sync --extra rerank`, torch solo-CPU). La imagen de Docker Compose lo incluye; la imagen publicada por la CI, no. El wrapper es el de la rama `session_10` del curso, adaptado a la configuración de este proyecto.
