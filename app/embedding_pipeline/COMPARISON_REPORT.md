# Comparación de estrategias de chunking

16 presupuestos de `data/budgets_sample.json` (54 componentes, uno de ellos el monolito `BUD-2024-016::MONO-001`, de 1.391 tokens) y las 6 consultas de `data/test_queries.json`. Embeddings con `text-embedding-3-small`; propositional y contextual_retrieval con `gpt-4o-mini`. Ejecutado el 1 de diciembre de 2026 con:

```bash
uv run python scripts/compare_chunkers.py --strategies all --output informe.md
```

Toda la comparación costó unos 0,013 $ y tardó algo más de un minuto. Las tablas son la salida del script; el análisis del final está escrito a mano.

## Estadísticas del corpus

Tokens por chunk (mínimo, p50, p95, máximo). Huérfanos: menos de 20 tokens. Obesos: más de 800.

| Estrategia | Chunks | Mín | p50 | p95 | Máx | Huérfanos (<20) | Obesos (>800) | Llamadas al trocear | Coste al trocear ($) | Coste de embeber ($) | Segundos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| structural | 54 | 66 | 79.5 | 99.5 | 1391 | 0 | 1 | 0 | 0.000000 | 0.000113 | 0.31 |
| fixed_size | 46 | 17 | 128.0 | 128.0 | 128 | 1 | 0 | 0 | 0.000000 | 0.000101 | 0.02 |
| recursive | 55 | 37 | 90.0 | 120.5 | 126 | 0 | 0 | 0 | 0.000000 | 0.000091 | 0.03 |
| sentence_window | 288 | 4 | 6.0 | 57.5 | 101 | 231 | 0 | 0 | 0.000000 | 0.000075 | 0.02 |
| hierarchical | 70 | 66 | 82.0 | 241.9 | 1473 | 0 | 2 | 0 | 0.000000 | 0.000204 | 0.02 |
| semantic | 40 | 15 | 76.5 | 172.1 | 1356 | 3 | 1 | 4 | 0.000087 | 0.000091 | 1.76 |
| propositional | 575 | 6 | 12.0 | 17.0 | 22 | 569 | 0 | 54 | 0.006698 | 0.000134 | 38.42 |
| contextual_retrieval | 54 | 110 | 134.0 | 160.4 | 1461 | 0 | 1 | 54 | 0.005306 | 0.000173 | 11.12 |

## Top-3 por consulta

### OAuth authentication for fintech mobile app

- **structural**: `BUD-2024-001::AUTH-001` (0.568) · `BUD-2024-001::NOTIF-004` (0.531) · `BUD-2024-001::PSD2-002` (0.522)
- **fixed_size**: `BUD-2024-001::w0` (0.514) · `BUD-2024-003::w0` (0.390) · `BUD-2024-002::w1` (0.356)
- **recursive**: `BUD-2024-001::r0` (0.551) · `BUD-2024-003::r0` (0.393) · `BUD-2024-001::r2` (0.373)
- **sentence_window**: `BUD-2024-001::AUTH-001::s0` (0.529) · `BUD-2024-006::VENDOR-001::s0` (0.446) · `BUD-2024-004::ONB-003::s0` (0.439)
- **hierarchical**: `BUD-2024-001::AUTH-001` (0.568) · `BUD-2024-001::NOTIF-004` (0.531) · `BUD-2024-001::PSD2-002` (0.522)
- **semantic**: `BUD-2024-001::sem0` (0.555) · `BUD-2024-003::sem0` (0.423) · `BUD-2024-001::sem1` (0.405)
- **propositional**: `BUD-2024-001::AUTH-001::p0` (0.594) · `BUD-2024-001::NOTIF-004::p1` (0.566) · `BUD-2024-001::AUTH-001::p9` (0.440)
- **contextual_retrieval**: `BUD-2024-001::AUTH-001` (0.493) · `BUD-2024-001::NOTIF-004` (0.464) · `BUD-2024-001::TXN-003` (0.454)

### real-time inventory synchronization

- **structural**: `BUD-2024-007::INV-003` (0.533) · `BUD-2024-011::STOCK-002` (0.463) · `BUD-2024-008::RESALE-003` (0.462)
- **fixed_size**: `BUD-2024-007::w1` (0.584) · `BUD-2024-008::w1` (0.526) · `BUD-2024-011::w0` (0.404)
- **recursive**: `BUD-2024-007::r1` (0.698) · `BUD-2024-008::r1` (0.556) · `BUD-2024-011::r0` (0.402)
- **sentence_window**: `BUD-2024-007::INV-003::s0` (0.865) · `BUD-2024-007::INV-003::s1` (0.731) · `BUD-2024-008::RESALE-003::s1` (0.595)
- **hierarchical**: `BUD-2024-007::INV-003` (0.533) · `BUD-2024-011::STOCK-002` (0.463) · `BUD-2024-008::RESALE-003` (0.462)
- **semantic**: `BUD-2024-007::sem1` (0.598) · `BUD-2024-008::sem1` (0.414) · `BUD-2024-011::sem0` (0.407)
- **propositional**: `BUD-2024-007::INV-003::p7` (0.819) · `BUD-2024-007::INV-003::p0` (0.785) · `BUD-2024-007::INV-003::p9` (0.716)
- **contextual_retrieval**: `BUD-2024-007::INV-003` (0.594) · `BUD-2024-011::STOCK-002` (0.424) · `BUD-2024-008::RESALE-003` (0.416)

### GDPR compliance and audit logging

- **structural**: `BUD-2024-009::CONSENT-004` (0.418) · `BUD-2024-012::EXPORT-003` (0.301) · `BUD-2024-001::TXN-003` (0.289)
- **fixed_size**: `BUD-2024-016::w11` (0.385) · `BUD-2024-009::w1` (0.346) · `BUD-2024-016::w10` (0.313)
- **recursive**: `BUD-2024-009::r2` (0.553) · `BUD-2024-016::r15` (0.421) · `BUD-2024-001::r1` (0.323)
- **sentence_window**: `BUD-2024-009::CONSENT-004::s1` (0.598) · `BUD-2024-009::CONSENT-004::s0` (0.568) · `BUD-2024-016::MONO-001::s18` (0.421)
- **hierarchical**: `BUD-2024-009::CONSENT-004` (0.418) · `BUD-2024-012::EXPORT-003` (0.301) · `BUD-2024-012::parent` (0.292)
- **semantic**: `BUD-2024-009::sem1` (0.612) · `BUD-2024-001::sem1` (0.314) · `BUD-2024-002::sem2` (0.300)
- **propositional**: `BUD-2024-009::CONSENT-004::p1` (0.648) · `BUD-2024-009::FHIR-001::p4` (0.554) · `BUD-2024-016::MONO-001::p84` (0.552)
- **contextual_retrieval**: `BUD-2024-009::CONSENT-004` (0.463) · `BUD-2024-012::EXPORT-003` (0.306) · `BUD-2024-002::REPORT-004` (0.292)

### database performance optimization

- **structural**: `BUD-2024-015::METER-001` (0.300) · `BUD-2024-001::TXN-003` (0.291) · `BUD-2024-015::DR-002` (0.289)
- **fixed_size**: `BUD-2024-016::w5` (0.366) · `BUD-2024-011::w1` (0.349) · `BUD-2024-016::w4` (0.345)
- **recursive**: `BUD-2024-016::r3` (0.363) · `BUD-2024-016::r2` (0.337) · `BUD-2024-016::r6` (0.319)
- **sentence_window**: `BUD-2024-016::MONO-001::s3` (0.363) · `BUD-2024-001::PSD2-002::s2` (0.360) · `BUD-2024-006::PAYOUT-003::s2` (0.360)
- **hierarchical**: `BUD-2024-015::METER-001` (0.300) · `BUD-2024-001::TXN-003` (0.291) · `BUD-2024-015::parent` (0.290)
- **semantic**: `BUD-2024-014::sem1` (0.391) · `BUD-2024-009::sem2` (0.333) · `BUD-2024-007::sem1` (0.306)
- **propositional**: `BUD-2024-016::MONO-001::p19` (0.399) · `BUD-2024-016::MONO-001::p10` (0.371) · `BUD-2024-016::MONO-001::p12` (0.366)
- **contextual_retrieval**: `BUD-2024-016::MONO-001` (0.287) · `BUD-2024-015::METER-001` (0.282) · `BUD-2024-004::PORT-001` (0.280)

### frontend dashboard with charts

- **structural**: `BUD-2024-010::CARE-003` (0.474) · `BUD-2024-003::DASH-004` (0.454) · `BUD-2024-013::SCADA-003` (0.428)
- **fixed_size**: `BUD-2024-010::w1` (0.471) · `BUD-2024-013::w1` (0.424) · `BUD-2024-005::w1` (0.378)
- **recursive**: `BUD-2024-003::r2` (0.511) · `BUD-2024-010::r1` (0.466) · `BUD-2024-005::r2` (0.386)
- **sentence_window**: `BUD-2024-013::SCADA-003::s0` (0.578) · `BUD-2024-003::DASH-004::s0` (0.550) · `BUD-2024-010::CARE-003::s0` (0.541)
- **hierarchical**: `BUD-2024-010::CARE-003` (0.474) · `BUD-2024-003::DASH-004` (0.454) · `BUD-2024-013::SCADA-003` (0.428)
- **semantic**: `BUD-2024-010::sem1` (0.407) · `BUD-2024-005::sem2` (0.386) · `BUD-2024-003::sem2` (0.353)
- **propositional**: `BUD-2024-010::CARE-003::p3` (0.531) · `BUD-2024-003::DASH-004::p4` (0.498) · `BUD-2024-016::MONO-001::p49` (0.496)
- **contextual_retrieval**: `BUD-2024-010::CARE-003` (0.454) · `BUD-2024-003::DASH-004` (0.439) · `BUD-2024-013::SCADA-003` (0.381)

### payment gateway integration

- **structural**: `BUD-2024-003::GATE-001` (0.547) · `BUD-2024-003::DASH-004` (0.507) · `BUD-2024-003::RECON-003` (0.490)
- **fixed_size**: `BUD-2024-003::w0` (0.488) · `BUD-2024-006::w1` (0.404) · `BUD-2024-003::w1` (0.403)
- **recursive**: `BUD-2024-003::r0` (0.525) · `BUD-2024-003::r2` (0.428) · `BUD-2024-006::r0` (0.410)
- **sentence_window**: `BUD-2024-003::GATE-001::s0` (0.712) · `BUD-2024-003::GATE-001::s1` (0.532) · `BUD-2024-002::SIGN-003::s0` (0.497)
- **hierarchical**: `BUD-2024-003::GATE-001` (0.547) · `BUD-2024-003::DASH-004` (0.507) · `BUD-2024-003::RECON-003` (0.490)
- **semantic**: `BUD-2024-003::sem1` (0.578) · `BUD-2024-003::sem0` (0.502) · `BUD-2024-001::sem1` (0.426)
- **propositional**: `BUD-2024-003::GATE-001::p2` (0.638) · `BUD-2024-003::GATE-001::p1` (0.634) · `BUD-2024-003::GATE-001::p0` (0.633)
- **contextual_retrieval**: `BUD-2024-003::GATE-001` (0.452) · `BUD-2024-003::DASH-004` (0.446) · `BUD-2024-003::RECON-003` (0.411)

## Análisis

Es una lectura informal: un top-3 por consulta, juzgado a ojo. Además, las similitudes no se pueden comparar en bruto entre estrategias, porque una consulta corta se parece más a un chunk corto. Las métricas formales (recall@k, NDCG con un conjunto etiquetado) llegan con las evals de recuperación.

- **Una similitud más alta no es un chunk más útil.** Las unidades pequeñas sacan los cosenos más altos: sentence_window llega a 0,865 en inventario y propositional a 0,819. Pero lo que recuperan es una frase suelta ("Component: Real-time inventory sync") sin horas ni contexto, y el estimador necesita el componente con sus horas. Sentence_window lo resuelve devolviendo la ventana (`metadata.window_text`); propositional no tiene ese mecanismo.
- **Sentence_window y propositional se llenan de huérfanos.** En sentence_window, 231 de 288 chunks son líneas como "Complexity: high", que se parecen a cualquier consulta de forma aleatoria. Propositional genera 575 chunks (diez veces más que structural, y diez veces más vectores que guardar y recorrer), con 54 llamadas al LLM.
- **El chunk obeso se pierde.** En "database performance optimization", structural no recupera nada del monolito, mientras que fixed_size, recursive, sentence_window y propositional devuelven trozos de él. Su vector promedia 1.391 tokens de temas distintos y no representa ninguno. Al chunker estructural le falta una red: partir con la recursiva los componentes de más de 800 tokens.
- **Contextual Retrieval no aporta sobre structural en este corpus.** El top-1 es el mismo en 5 de 6 consultas, y la similitud baja en 4 (OAuth: 0,493 frente a 0,568). El chunk estructural ya lleva la cabecera del proyecto: el párrafo del LLM ("The chunk details the … component of the … project") repite ese contexto y diluye el vector. La técnica está pensada para trozos que pierden el contexto al cortar documentos largos, como los de fixed_size o recursive. Aquí cuesta 54 llamadas y 11 s para nada.
- **Fixed_size corta sin respetar componentes.** Una ventana mezcla el final de un componente con el principio del siguiente, así que su chunk no se puede atribuir a un componente ni a sus horas. Recursive corta en las fronteras de párrafo y queda casi siempre por encima en similitud.
- **Hierarchical da el mismo top-k que structural.** Los hijos son los mismos chunks. El padre solo aparece en las consultas flojas, con similitudes bajas (≈0,29). Su valor no es recuperar, sino devolver el presupuesto entero al LLM una vez localizado el componente.
- **Semantic mezcla componentes.** Con el percentil 95 hay uno o dos cortes por presupuesto, que no coinciden con las fronteras de componente. La pasada extra de embeddings es barata (0,00009 $), pero los tamaños son muy irregulares: de 15 a 1.356 tokens.

**Recomendación para el estimador:** chunking estructural con la cabecera del presupuesto, el padre jerárquico para la generación y una partición recursiva de los componentes obesos. Ninguna estrategia de pago mejora la recuperación lo suficiente para justificar sus llamadas en ingesta.
