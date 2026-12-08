# Diagnóstico arquitectónico — Sesión 09 (pre-work)

Estado del servicio tras las Sesiones 06–08 (rama `main`, commit `a4694cc`), observado ejecutando
el sistema real con `examples/transcripts/02_ambiguous.txt` (cliente: tienda gourmet que quiere
vender online, un club de puntos, un panel de ventas, pago con tarjeta y un correo por pedido).

Corpus en el almacén vectorial en el momento del trace: **16 presupuestos históricos, 54 chunks**
(un chunk por componente del presupuesto, con `estimated_hours` en el texto y en la metadata).
Sectores: finanzas 5, ecommerce 4, salud 4, industrial 3. Nada de retail gourmet, fidelización
ni paneles de métricas.

---

## 1. Diagrama de la arquitectura actual

Este repositorio no tiene un backend de negocio separado: la interfaz Streamlit habla
directamente con el servicio IA. La capa intermedia queda marcada como inexistente.

```mermaid
flowchart TB
  subgraph FE["Frontend"]
    ST["Streamlit<br/>chat de estimación<br/>(transcripción + adjuntos)"]
    PG["Páginas 1_Ingesta<br/>y 2_Chunking"]
  end

  BN["Backend de negocio<br/>(no existe en este repo)"]:::absent

  subgraph AI["Servicio IA (FastAPI)"]
    direction TB

    subgraph CAGPATH["Camino de estimación (CAG) — Sesiones 2-5"]
      EP1["POST /api/v1/estimate<br/>POST /api/v1/sessions/{id}/estimate<br/>POST .../estimate-acb"]
      SVC["services/estimation<br/>guardrails entrada → prompt → LLM → guardrails salida"]
      EX["prompts/estimation/v1/examples.j2<br/>few-shot FIJOS escritos a mano"]
      CCH["Cachés: exacta + semántica (Redis)"]
      ACB["Actor-Critic-Boss · conversación · compresión"]
    end

    subgraph INGPATH["Ingesta (offline) — Sesión 6"]
      EP2["/api/v1/ingestion/*"]
      ING["ingestion/: catálogo → parsers → limpieza → PII → documentos"]
    end

    subgraph VECPATH["Almacén vectorial — Sesiones 7-8"]
      EP3["POST /embeddings/ingest<br/>POST /embeddings/compare"]
      CHK["embedding_pipeline/: chunker + 7 estrategias"]
      EMB["OpenAIEmbedder<br/>text-embedding-3-small (1536)"]
      EP4["POST /search<br/>{query ≤ 2000 car., k}"]
    end
  end

  subgraph DATA["Almacenamiento"]
    PGV[("Postgres + pgvector<br/>documents · chunks vector(1536)<br/>ingestion_jobs · pseudonym_mappings")]
    RD[("Redis<br/>cachés")]
  end

  LLM["LLM (Claude / OpenAI)"]

  ST --> EP1
  PG --> EP2
  PG --> EP3
  EP1 --> SVC
  SVC --> EX
  SVC --> CCH --> RD
  SVC --> ACB
  SVC --> LLM
  EP2 --> ING --> PGV
  EP3 --> CHK --> EMB --> PGV
  EP4 --> EMB
  EP4 --> PGV

  SVC -.-x|"SIN CONEXIÓN: /search nunca alimenta el prompt"| EP4

  classDef absent fill:#eee,stroke:#999,stroke-dasharray: 4 4,color:#777;
  style CAGPATH fill:#e8f1ff,stroke:#3b6fd4
  style VECPATH fill:#e6f6e6,stroke:#2d8a2d
  style INGPATH fill:#f3ecff,stroke:#7a4fd1
```

**Dónde acaba lo implementado.** El camino de estimación (azul) y el almacén vectorial (verde) son
dos islas. El único punto donde se tocan es `app/main.py`, que registra ambos routers; ningún
módulo de `services/` importa `embedding_pipeline` (comprobado con `grep`). Una transcripción que
entra por `/estimate` se estima con los ejemplos fijos de `examples.j2` y el almacén vectorial no
se consulta. Y lo que entra por `/search` termina en una lista de chunks que nadie consume.

---

## 2. Trace anotado de `02_ambiguous.txt`

Entorno: `docker compose up -d` con el stack levantado (API en `localhost:8000`, Postgres en
`localhost:5432`) y `OPENAI_API_KEY` en `.env`. La transcripción tiene 2 854 caracteres y 890 tokens.

### Paso 1 — Embeber la transcripción completa

El servicio no expone un endpoint que devuelva el vector (solo lo calcula por dentro en `/search`),
así que uso un script cliente de pocas líneas que llama al mismo `OpenAIEmbedder`:

```python
# trace_step1.py (se ejecuta con: uv run python trace_step1.py vec_full.json)
import json
import math
import sys

import tiktoken

sys.path.insert(0, ".")
from app.embedding_pipeline.embedder import OpenAIEmbedder

text = open("examples/transcripts/02_ambiguous.txt", encoding="utf-8").read()
tokens = len(tiktoken.get_encoding("cl100k_base").encode(text))
vector = OpenAIEmbedder().embed_one(text)
norm = math.sqrt(sum(x * x for x in vector))
print(f"chars={len(text)} tokens={tokens}")
print(f"dimension={len(vector)} norm={norm:.6f}")
print(f"first={vector[0]!r} last={vector[-1]!r}")
print("first5=", [round(x, 5) for x in vector[:5]])
json.dump(vector, open(sys.argv[1], "w"))
```

Respuesta cruda:

```
chars=2854 tokens=890
dimension=1536 norm=0.999691
first=0.00623321533203125 last=0.019012451171875
first5= [0.00623, 0.0293, -0.03152, -0.03461, 0.0022]
```

**Comentario.** El vector tiene 1536 dimensiones y norma ≈ 1, normalizado como los de OpenAI, así que
la distancia coseno es comparable. La primera y la última componente (0,006 y 0,019) no significan nada por
separado: el significado está repartido por todo el vector. Lo que sí representa es un único punto
que mezcla todo lo que dice la transcripción, incluidos los rodeos (la tienda del padre, el cuaderno,
el primo de Francia). Es un promedio semántico de la conversación entera, no de lo que el cliente quiere construir.

### Paso 2 — Búsqueda semántica (top-5)

**2a. Transcripción completa contra `/search`:**

```bash
python -c "import json; t=open('examples/transcripts/02_ambiguous.txt',encoding='utf-8').read(); json.dump({'query':t,'k':5}, open('full.json','w'))"
curl -s -w "\nHTTP %{http_code}\n" -X POST localhost:8000/search \
  -H "Content-Type: application/json" --data @full.json
```

```
{"detail":[{"type":"value_error","loc":["body","query"],"msg":"Value error, la consulta no puede pasar de 2.000 caracteres","input":"Reunión exploratoria — sin título claro todavía\nCliente: Rubén Castaño ...
HTTP 422
```

**Comentario.** El endpoint rechaza la transcripción: pasa de 2 000 caracteres. `POST /api/v1/estimate`
la rechaza igual (`"String should have at most 2000 characters"`, HTTP 422, comprobado con
`curl` y `project_type=web_saas`). Hoy el sistema no admite una reunión real de 5 minutos.

**2b. Primeros 2 000 caracteres de la transcripción contra `/search`** (lo máximo que admite):

```bash
python -c "import json; t=open('examples/transcripts/02_ambiguous.txt',encoding='utf-8').read(); json.dump({'query':t[:2000],'k':5}, open('trunc.json','w'))"
curl -s -X POST localhost:8000/search -H "Content-Type: application/json" --data @trunc.json
```

Respuesta cruda (HTTP 200), formateada con sangría. Solo se ha recortado el campo `query`, que
repite los 2000 caracteres enviados:

```json
{
  "query": "Reunión exploratoria — sin título claro todavía\nCliente: Rubén Castaño (gerente, Casa Castaño — tienda de productos gour … [eco de la consulta: los 2000 caracteres enviados, recortado aquí]",
  "k": 5,
  "search_time_ms": 6378,
  "results": [
    {
      "chunk_id": 17,
      "document_id": 5,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Cart and checkout service\nDescription: Stateless cart service with promotion engine, tax calculation and a checkout orchestration that integrates the payment provider.\nTech stack: node, redis, postgresql\nComplexity: high\nEstimated hours: 140",
      "distance": 0.597296,
      "metadata": {
        "year": 2024,
        "budget_id": "BUD-2024-005",
        "complexity": "high",
        "tech_stack": [
          "node",
          "redis",
          "postgresql"
        ],
        "component_id": "CART-002",
        "client_sector": "ecommerce",
        "estimated_hours": 140,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 16,
      "document_id": 5,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Product catalog API\nDescription: GraphQL catalog API with faceted search, inventory availability and multi-currency pricing backed by Elasticsearch.\nTech stack: node, graphql, elasticsearch\nComplexity: medium\nEstimated hours: 150",
      "distance": 0.60537,
      "metadata": {
        "year": 2024,
        "budget_id": "BUD-2024-005",
        "complexity": "medium",
        "tech_stack": [
          "node",
          "graphql",
          "elasticsearch"
        ],
        "component_id": "CATALOG-001",
        "client_sector": "ecommerce",
        "estimated_hours": 150,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 19,
      "document_id": 5,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Storefront PWA\nDescription: Progressive web app storefront consuming the headless APIs with server-side rendering for SEO.\nTech stack: next_js, react\nComplexity: low\nEstimated hours: 60",
      "distance": 0.631746,
      "metadata": {
        "year": 2024,
        "budget_id": "BUD-2024-005",
        "complexity": "low",
        "tech_stack": [
          "next_js",
          "react"
        ],
        "component_id": "STORE-004",
        "client_sector": "ecommerce",
        "estimated_hours": 60,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 18,
      "document_id": 5,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Personalized recommendations\nDescription: Collaborative-filtering recommendations served from a feature store and exposed as a low-latency API for product and cart pages.\nTech stack: node, redis\nComplexity: medium\nEstimated hours: 110",
      "distance": 0.63177,
      "metadata": {
        "year": 2024,
        "budget_id": "BUD-2024-005",
        "complexity": "medium",
        "tech_stack": [
          "node",
          "redis"
        ],
        "component_id": "RECO-003",
        "client_sector": "ecommerce",
        "estimated_hours": 110,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 26,
      "document_id": 7,
      "chunk_type": "budget_component",
      "content": "[Project: Grocery delivery app with slot booking and route optimization]\n[Client sector: ecommerce | Year: 2024 | Main tech: go]\n\nComponent: Real-time inventory sync\nDescription: Near-real-time inventory synchronization from store systems with out-of-stock substitution suggestions.\nTech stack: go, kafka\nComplexity: medium\nEstimated hours: 120",
      "distance": 0.639928,
      "metadata": {
        "year": 2024,
        "budget_id": "BUD-2024-007",
        "complexity": "medium",
        "tech_stack": [
          "go",
          "kafka"
        ],
        "component_id": "INV-003",
        "client_sector": "ecommerce",
        "estimated_hours": 120,
        "main_technology": "go"
      }
    }
  ]
}
```

Resumen de la respuesta:

```
distance  chunk  doc  budget        component
0.5973    17     5    BUD-2024-005  Cart and checkout service
0.6054    16     5    BUD-2024-005  Product catalog API
0.6317    19     5    BUD-2024-005  Storefront PWA
0.6318    18     5    BUD-2024-005  Personalized recommendations
0.6399    26     7    BUD-2024-007  Real-time inventory sync
```

**Comentario.** Cuatro componentes de un mismo presupuesto, BUD-2024-005 (tienda *headless*), más "Real-time inventory
sync" de BUD-2024-007 (reparto de comida a domicilio, ecommerce). Ese sí roza una necesidad real: el
cliente quiere ver el stock en el panel. Recortar la transcripción no cambia el fondo del resultado.

**2c. Vector de la transcripción completa directo contra el almacén** (el endpoint no acepta vectores,
así que uso la misma función `nearest_chunks` que usa `/search`, con el vector del paso 1):

```bash
PYTHONUTF8=1 DATABASE_URL="postgresql+psycopg://estimador:estimador@localhost:5432/estimador" \
  uv run python trace_step2.py vec_full.json     # ver el script en el apéndice
```

```
## Transcripcion completa (890 tokens), k=5
0.6083 chunk=16 doc=5 BUD-2024-005 | Product catalog API
0.6138 chunk=17 doc=5 BUD-2024-005 | Cart and checkout service
0.6372 chunk=18 doc=5 BUD-2024-005 | Personalized recommendations
0.6388 chunk=19 doc=5 BUD-2024-005 | Storefront PWA
0.6444 chunk=27 doc=8 BUD-2024-008 | Returns portal

## Distancias sobre los 54 chunks: min=0.6083 p25=0.6868 mediana=0.7057 max=0.7751 (rango=0.1669)
## Distancia del top-1 al top-5: 0.6083 -> 0.6444
## Documentos en el top-10: {5: 4, 8: 1, 7: 2, 11: 1, 3: 1, 15: 1}
```

**Comentario.** Con el texto completo el top-5 es casi igual que con el texto recortado de 2b: los mismos cuatro componentes de BUD-2024-005, con "Returns portal" en lugar de "Real-time inventory sync". Las distancias
son altas (la mejor, 0,61: casi nada es "muy parecido") y están comprimidas: los 54 chunks caen en un
rango de solo 0,167, y del primero al quinto hay 0,036.

**Controles** (mismo script) para saber si esas distancias significan algo:

```
## Intencion destilada (EN): 'online store for gourmet food with loyalty points program, sales dashboard, card payments and order confirmation emails'
0.4993 chunk=17 | Cart and checkout service
0.5596 chunk=16 | Product catalog API
0.5658 chunk=26 | Real-time inventory sync
0.5669 chunk=21 | Split order management
0.5679 chunk=18 | Personalized recommendations

## Intencion destilada (ES): 'tienda online de productos gourmet con programa de puntos, panel de ventas, pago con tarjeta y correo de confirmacion de pedido'
0.6249 chunk=17 | Cart and checkout service
0.6485 chunk=16 | Product catalog API
0.6732 chunk=19 | Storefront PWA
0.6754 chunk=18 | Personalized recommendations
0.6796 chunk=21 | Split order management

## Control fuera de dominio: 'quantum chemistry simulation of protein folding on GPU clusters'
0.7497 chunk=10 | Real-time fraud detection
0.7510 chunk=51 | Demand-response engine
0.7518 chunk=15 | Client onboarding and risk profiling
0.7582 chunk=44 | Predictive maintenance models
0.7587 chunk=13 | Portfolio optimization service
```

### Paso 3 — Lectura de los chunks devueltos

Resultado de 2c (el que usaría el sistema si pudiera usar la transcripción completa):

| # | Chunk | Presupuesto histórico | Sector | ¿Relevante para Casa Castaño? |
|---|---|---|---|---|
| 1 | Product catalog API (16) | BUD-2024-005, tienda *headless* con recomendaciones personalizadas | ecommerce | **Sí.** El cliente quiere vender sus productos por internet. |
| 2 | Cart and checkout service (17) | BUD-2024-005 | ecommerce | **Sí, bastante.** Cubre el pago con tarjeta y el carrito abandonado. Trae `Estimated hours: 140`. |
| 3 | Personalized recommendations (18) | BUD-2024-005 | ecommerce | **Dudoso.** El cliente no pidió recomendaciones. Es de la misma tienda y entra por cercanía temática. |
| 4 | Storefront PWA (19) | BUD-2024-005 | ecommerce | **Parcial.** Es la parte visible de una tienda online, aunque el cliente no habla de PWA. |
| 5 | Returns portal (27) | BUD-2024-008, gestión de devoluciones de moda | ecommerce | **No.** No mencionó devoluciones. Entra por "tienda" y "cliente". |

**Lectura honesta.** El tema general está bien acertado: el sistema entiende que es un ecommerce. Pero
**de las cuatro necesidades concretas** del cliente (club de puntos, panel de ventas con stock,
pago con tarjeta, correo por pedido) **solo el pago está cubierto** por un chunk. Del club de puntos y del
panel de ventas no aparece nada, y el sistema no puede decir que "no tiene referencia para esto":
devuelve cinco resultados con aire de normalidad. Cuatro de los cinco chunks son de un solo
presupuesto. Mi reacción de lector fue "bien, acertó el tema", y eso es peligroso: parece más
útil de lo que es.

---

## 3. Diagnóstico: cinco fallos identificados

### Fallo 1 — El almacén vectorial no está conectado a la generación
- **Problema observado:** `/estimate` y `/search` son dos caminos separados. La estimación de
  `02_ambiguous.txt` se haría con los 3 ejemplos fijos de `examples.j2` (una cadena de cafeterías,
  un distribuidor eléctrico), no con los chunks que el paso 2 acaba de encontrar (BUD-2024-005,
  checkout con 140 h). El `grep` de imports lo confirma: ningún módulo de `services/` usa `embedding_pipeline`.
- **Causa probable:** la Sesión 8 se planteó como "construir el almacén y la búsqueda" y se probó
  de forma aislada; nadie ha escrito el paso que lleva los resultados al prompt (augmentation).
- **Propuesta de solución:** una etapa de *augmentation* que convierta los chunks recuperados en el
  bloque de ejemplos del prompt (en lugar de los fijos), con la procedencia (`budget_id`) para poder
  citarlos, y un conductor que orqueste "recuperar → ensamblar → generar".

### Fallo 2 — La consulta es la transcripción cruda y además no cabe
- **Problema observado:** `/search` y `/estimate` devuelven HTTP 422 con la transcripción de
  2 854 caracteres (límite de 2 000; paso 2a). Y cuando se salta el límite embebiendo todo, el vector
  mezcla la historia de la tienda del padre, el cuaderno y el primo de Francia con lo que se quiere construir:
  mejor distancia 0,608 frente a **0,499** con la intención destilada en una frase (mismo idioma que el corpus).
- **Causa probable:** el sistema trata la transcripción como si fuera una consulta de búsqueda.
  Falta una etapa que convierta la conversación en consultas; el límite de 2 000 caracteres es un
  guardarraíl pensado para frases cortas.
- **Propuesta de solución:** una etapa de reformulación que extraiga de la transcripción las
  necesidades del cliente (tienda online, fidelización, panel, pagos, notificaciones) y las
  convierta en consultas cortas y autocontenidas, separadas por necesidad.

### Fallo 3 — Los resultados siempre salen igual de "seguros": no hay umbral ni noción de "no sé"
- **Problema observado:** una consulta absurda (química cuántica en GPU) devuelve 5 resultados a
  0,750–0,759, mientras que la mejor coincidencia real tenía 0,597 y los 54 chunks caen en un rango de
  0,167. La diferencia entre "relevante" y "ruido" es de unos 0,15, y entre el chunk 1 y el 5 de la transcripción, 0,036.
- **Causa probable:** `nearest_chunks` hace `ORDER BY distance LIMIT k` sin umbral. Siempre
  devuelve k, aunque ninguno sirva. Y la compresión de distancias hace que un umbral fijo sea frágil.
- **Propuesta de solución:** retrieval con *top-k + umbral* calibrado sobre este corpus (y quizá
  relativo al mejor resultado), y una señal explícita de "evidencia insuficiente" que el generador pueda
  usar para decir que no tiene referencias de esa necesidad en lugar de inventarlas.

### Fallo 4 — Un solo presupuesto domina el top-k y no se cubren las necesidades
- **Problema observado:** en el paso 2c, 4 de los 5 chunks son del mismo presupuesto (BUD-2024-005)
  y en el top-10 sigue habiendo 4 de ese documento. El club de puntos y el panel de ventas no
  tienen ningún chunk, mientras que "Personalized recommendations" y "Returns portal" entran sin
  que el cliente los pidiera.
- **Causa probable:** se hace una única consulta con un único vector, y el top-k puro premia los
  chunks más parecidos entre sí. No hay diversidad por documento, ni una búsqueda por necesidad.
  Además `/search` no admite filtros (sector, año, tecnología), aunque la metadata ya está en JSONB
  con índice GIN y en cada chunk (`client_sector`, `main_technology`, `estimated_hours`).
- **Propuesta de solución:** recuperar **por necesidad** (varias consultas del Fallo 2) y combinar
  los resultados limitando cuántos chunks aporta cada presupuesto; añadir filtros sobre metadata
  cuando la transcripción los permita.

### Fallo 5 — El idioma de la transcripción no coincide con el del corpus
- **Problema observado:** la misma intención dicha en español da distancias bastante peores que en
  inglés: top-1 **0,625 (ES) frente a 0,499 (EN)**, y los cinco primeros 0,625–0,680 frente a
  0,499–0,568. Los chunks están en inglés; la transcripción, en español.
- **Causa probable:** no hay ninguna normalización de idioma entre la consulta y el corpus. El
  modelo de embeddings es multilingüe, pero la similitud entre idiomas sale más baja que dentro
  del mismo idioma.
- **Propuesta de solución:** unificar el idioma en la etapa de reformulación (formular las consultas
  en el idioma del corpus) o indexar el corpus también en español; en cualquier caso medirlo, para
  no perder esos 0,12 de distancia.

### Otros
- **PII en la consulta.** `/search` no pasa por los guardarraíles de entrada que sí tiene `/estimate`:
  el nombre real del cliente ("Rubén Castaño", "Casa Castaño") se envía a OpenAI para embeber.
- **El corpus no cubre lo pedido.** No hay presupuestos de retail, fidelización ni paneles de
  métricas; con 16 presupuestos, ni la mejor recuperación podría fundamentar esas partidas. Hace falta
  saber cuándo el corpus no llega (Fallo 3).
- **Las transcripciones no están en el almacén.** `document_type` solo tiene `historical_budget`; el
  chunker estructural solo entiende presupuestos JSON, aunque la ingesta ya parsea transcripciones.
- **Sin presupuesto de contexto.** Nada decide cuántos chunks caben en el prompt ni los ordena.

---

## 4. Propuesta de evolución arquitectónica

Lo nuevo va en **verde y con borde grueso**; lo que se modifica, en **naranja**; el resto es lo que
ya existe en la sección 1.

```mermaid
flowchart TB
  subgraph FE["Frontend"]
    ST["Streamlit<br/>chat de estimación"]
    PG["Páginas Ingesta/Chunking"]
  end

  BN["Backend de negocio<br/>(sigue sin existir)"]:::absent

  subgraph AI["Servicio IA (FastAPI)"]
    direction TB
    EP1["POST /api/v1/estimate<br/>sesiones · estimate-acb"]

    COND["NUEVO · Conductor RAG<br/>services/rag_estimation<br/>orquesta las etapas"]:::new

    subgraph NEWSTAGES["Etapas nuevas"]
      direction TB
      NEED["NUEVO · Extractor de necesidades<br/>transcripción → lista de necesidades<br/>(consultas cortas, idioma del corpus)"]:::new
      RET["NUEVO · Retriever por necesidad<br/>top-k + umbral calibrado<br/>+ filtros de metadata"]:::new
      SEL["NUEVO · Selector con diversidad<br/>máx. N chunks por presupuesto<br/>+ señal 'sin evidencia'"]:::new
      AUG["NUEVO · Ensamblador de contexto<br/>chunks → bloque de ejemplos<br/>con budget_id y horas"]:::new
    end

    SVC["services/estimation (existente)<br/>guardrails → prompt → LLM → guardrails"]:::mod
    EX["examples.j2 fijos<br/>pasan a ser el respaldo<br/>si no hay evidencia"]:::mod
    EP4["POST /search (existente)<br/>pasa a usar el Retriever"]:::mod
    GRD["Guardrails de entrada<br/>(ahora también antes de embeber)"]:::mod
    EVAL["NUEVO · Evaluación de retrieval<br/>conjunto etiquetado: transcripción →<br/>chunks esperados (recall@k)"]:::new
  end

  subgraph DATA["Almacenamiento"]
    PGV[("Postgres + pgvector<br/>(sin cambios)")]
    RD[("Redis cachés")]
  end
  LLM["LLM"]

  ST --> EP1 --> COND
  COND --> GRD --> NEED
  NEED -->|"necesidades[]"| RET
  RET -->|"candidatos + distancias"| SEL
  SEL -->|"chunks elegidos + huecos"| AUG
  AUG -->|"ejemplos + procedencia"| SVC
  EX -.->|respaldo| SVC
  RET --> PGV
  EP4 --> RET
  SVC --> RD
  SVC --> LLM
  EVAL -.->|mide| RET
  EVAL -.->|mide| SEL

  classDef new fill:#d9f7d9,stroke:#1b7a1b,stroke-width:3px;
  classDef mod fill:#ffe9cc,stroke:#d9822b;
  classDef absent fill:#eee,stroke:#999,stroke-dasharray: 4 4,color:#777;
```

**Responsabilidades, datos y prioridad.** El **extractor de necesidades** convierte la transcripción
en consultas cortas en el idioma del corpus (fallos 2 y 5). El **retriever** busca por necesidad con
umbral y filtros; el **selector** limita los chunks por presupuesto y marca como "hueco" lo que no tiene
evidencia (fallos 3 y 4). El **ensamblador** pasa los elegidos al prompt con `budget_id` y horas, y el
**conductor** une las etapas (fallo 1). La **evaluación** mide recall@k sobre transcripciones etiquetadas.
Flujo de datos: transcripción → `necesidades[]` → candidatos con distancia → chunks elegidos + huecos →
ejemplos con procedencia → prompt. **Atacaría primero el extractor de necesidades:** está en la raíz de
tres de los cinco fallos y mejora todo lo que viene detrás sin tocar el almacén; en el trace, la intención
destilada en inglés baja la mejor distancia de 0,608 a 0,499 sin cambiar ni un chunk.

---

## Apéndice: script del paso 2c / controles

```python
# trace_step2.py — uso: uv run python trace_step2.py vec_full.json
import asyncio
import json
import statistics
import sys
from collections import Counter

sys.path.insert(0, ".")
from app.embedding_pipeline.db import get_sessionmaker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.store import nearest_chunks

CONTROLS = [
    (
        "Intencion destilada (EN)",
        "online store for gourmet food with loyalty points program, sales dashboard, "
        "card payments and order confirmation emails",
    ),
    (
        "Intencion destilada (ES)",
        "tienda online de productos gourmet con programa de puntos, panel de ventas, "
        "pago con tarjeta y correo de confirmacion de pedido",
    ),
    ("Control fuera de dominio", "quantum chemistry simulation of protein folding on GPU clusters"),
]


def component(row) -> str:
    flat = " ".join(row.content.split())
    return flat.split("Component:")[1].split("Description:")[0].strip()


def show(rows, with_doc: bool = True) -> None:
    for r in rows:
        doc = f" doc={r.document_id} {r.meta.get('budget_id')}" if with_doc else ""
        print(f"{r.distance:.4f} chunk={r.id}{doc} | {component(r)}")


async def main() -> None:
    full = json.load(open(sys.argv[1]))
    async with get_sessionmaker()() as s:
        print("## Transcripcion completa (890 tokens), k=5")
        show(await nearest_chunks(s, full, 5))
        ranked = await nearest_chunks(s, full, 1000)
        d = [r.distance for r in ranked]
        q = statistics.quantiles(d, n=4, method="inclusive")
        print(
            f"\n## Distancias sobre los {len(d)} chunks: min={min(d):.4f} p25={q[0]:.4f} "
            f"mediana={statistics.median(d):.4f} max={max(d):.4f} (rango={max(d) - min(d):.4f})"
        )
        print(f"## Distancia del top-1 al top-5: {d[0]:.4f} -> {d[4]:.4f}")
        print(f"## Documentos en el top-10: {dict(Counter(r.document_id for r in ranked[:10]))}")
        emb = OpenAIEmbedder()
        for label, query in CONTROLS:
            print(f"\n## {label}: {query!r}")
            show(await nearest_chunks(s, emb.embed_one(query), 5), with_doc=False)


asyncio.run(main())
```
