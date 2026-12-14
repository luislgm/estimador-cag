# Session 10 retrieval evaluation (54 chunks, 5 golden queries)

| Config | Search | Rerank | Precision@5 | Hit@1 | Latency p50 (ms) | Latency p95 (ms) | Rerank p50 (ms) |
|---|---|---|---:|---:|---:|---:|---:|
| C | Vector | Yes | 0.92 | 5/5 | 1378.7 | 6363.1 | 1325.1 |
| D | Hybrid | Yes | 0.92 | 5/5 | 3457.9 | 6031.9 | 3395.2 |

Retrieval latency only, 5 timed runs per query after a warm-up (25 per configuration). Query embedding (OpenAI, the same for all configurations): median 793 ms. Reranker model load: 44.6 s, once per process. recall_k=20, rrf_k=60, k=5.

## Precision@5 per query

| Query | C | D |
|---|---:|---:|
| q1_gourmet_shop | 0.8 | 0.8 |
| q2_banking_app | 1.0 | 1.0 |
| q3_telemedicine | 0.8 | 0.8 |
| q4_predictive_maintenance | 1.0 | 1.0 |
| q5_warehouse_logistics | 1.0 | 1.0 |

## Top-5 per query (budget_id, * = relevant)

**q1_gourmet_shop**: Online shop for a gourmet food store: product catalog, shopping cart, card payments at checkout, stock visibility and order confirmation emails.
Relevant: BUD-2024-005, BUD-2024-006, BUD-2024-007

- C: 2024-005* · 2024-005* · 2024-005* · 2024-007* · 2024-008
- D: 2024-005* · 2024-005* · 2024-005* · 2024-007* · 2024-016

**q2_banking_app**: Backend for a mobile banking app: customer login with OAuth 2.0, PSD2 open banking connectors to other banks and a transaction ledger.
Relevant: BUD-2024-001, BUD-2024-016

- C: 2024-001* · 2024-001* · 2024-001* · 2024-001* · 2024-016*
- D: 2024-001* · 2024-001* · 2024-001* · 2024-001* · 2024-016*

**q3_telemedicine**: Telemedicine platform for a private clinic: patients book appointments, have video consultations with doctors, and records are exchanged with the hospital EHR through HL7 FHIR.
Relevant: BUD-2024-009, BUD-2024-010

- C: 2024-009* · 2024-009* · 2024-009* · 2024-009* · 2024-012
- D: 2024-009* · 2024-009* · 2024-009* · 2024-009* · 2024-012

**q4_predictive_maintenance**: IoT system that collects sensor data from industrial machines and predicts failures before they happen, with a dashboard for the plant operators.
Relevant: BUD-2024-013, BUD-2024-015

- C: 2024-013* · 2024-013* · 2024-013* · 2024-015* · 2024-015*
- D: 2024-013* · 2024-013* · 2024-013* · 2024-015* · 2024-015*

**q5_warehouse_logistics**: Logistics software for a distribution warehouse: stock management, loading dock scheduling and route optimization for the delivery vans.
Relevant: BUD-2024-014, BUD-2024-007

- C: 2024-007* · 2024-007* · 2024-007* · 2024-014* · 2024-014*
- D: 2024-007* · 2024-007* · 2024-007* · 2024-014* · 2024-014*

