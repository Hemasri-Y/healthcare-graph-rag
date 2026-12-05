# Healthcare Graph RAG: LangGraph + MCP + SRE / RCA / Red-Team agents

Implementation of the PwC hackathon case study *"Autonomous Healthcare Graph RAG with Multi-Agent SRE, Observability & Red Teaming"*
(spec: [SalurSP/PWC-Hackathon](https://github.com/SalurSP/PWC-Hackathon)). The system runs end to end locally (`scripts/run_local.sh`).
Azure deployment assets (Dockerfile, `scripts/deploy_azure.sh`, Blob/Cosmos adapters) are included and have not been run against a live Azure account.
Detailed verification notes: [docs/verification.md](docs/verification.md).

## Architecture

```mermaid
flowchart LR
  subgraph Ingest["Steps 1-6 (src/hgrag/ingest.py, kg.py, store.py)"]
    D[PDF / DOCX / FHIR-JSON / MD] --> C[Section-aware chunks 500/50]
    C --> T[Rule-based triples + canonical entity resolution]
    T --> G[(Property graph)]
    C --> V[(BGE vectors: entity, community, chunk)]
    G --> S[(Blob snapshot + adjacency partitioned by hospital_tenant_id)]
  end
  subgraph Query["LangGraph (src/hgrag/graph.py)"]
    Q[query] --> GU[guard: PHI redact + injection / jailbreak / diagnosis screen]
    GU --> SG[sre_gate: circuit, hop cap, route]
    SG --> CA[semantic cache 0.94]
    CA -- miss --> R[retrieve: RRF entry points, 1-3 hop, top-15 prune]
    R --> SY[synthesize: extractive, temp 0]
    SY --> VE[verify: citation_verifier per claim]
    VE --> F[finalize: async JSON trace]
    CA -- hit --> F
    F --> SO[sre_observe]
    SO -- alert --> RCA[rca: markdown report]
  end
  R -. MCP .-> M1[mcp-azure-cosmos-graph]
  F -. MCP .-> M3[mcp-telemetry-store]
  M2[mcp-clinical-terminology]
```

Hyper-parameters (all six, `src/hgrag/config.py`): chunk 500/50, `max_hops`=2 (1-3), top-K edges 15, `rrf_k`=60, temperatures 0.0 / 0.1,
cache threshold 0.94.

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt     # requirements.lock = the exact tested versions
.venv/bin/python -m pytest -q                                          # 76 tests (13 need the cached BGE model; -m "not slow" skips them)
scripts/run_local.sh start                                             # http://127.0.0.1:8000  (stop | status | restart | logs)
.venv/bin/python scripts/verify_live.py --state-dir .run/state         # 28 black-box checks against the running service
PYTHONPATH=src .venv/bin/python -m hgrag.eval --embedder bge           # KPI table
PYTHONPATH=src .venv/bin/python scripts/incident_drill.py              # in-process drill, regenerates docs/RCA_report.md
RUN_DIR=.run_drill PORT=8002 HGR_ENABLE_FAULTS=1 scripts/run_local.sh start && .venv/bin/python scripts/live_drill.py   # drill over HTTP
k6 run -e BASE_URL=http://127.0.0.1:8000 tests/load/k6_stress_test.js
jmeter -n -t tests/load/jmeter_plan.jmx -Jhost=127.0.0.1 -Jport=8000 -Jtp_duration=150 -Jen_duration=270 -l out.jtl -e -o report/
```
Model weights must already be in the Hugging Face cache (the app loads them with `local_files_only`). `HGR_EMBEDDER=hash` is an offline
deterministic embedder for tests only. `HGR_USE_MCP=1` routes retrieval through the MCP graph server. The service binds to 127.0.0.1 and runs one
worker (cache and SRE state are in-process); authentication is not included, so place it behind your own gateway before exposing it.

## Behaviour worth knowing
- **Abstention:** if no entity in the question maps to the graph and nothing is semantically close (dense similarity < 0.62), the answer is "Insufficient verified evidence" with no citations.
- **`status: degraded`:** returned when the SRE has capped `max_hops` or switched to the fallback route. Such answers can omit second-hop evidence; `degraded_reasons` says why.
- **Greetings** ("hi", "what can you do?") get an intro with example questions. Other off-topic chit-chat may be declined by the semantic guard with a neutral message.
- **Upstream failure:** HTTP 502 (503 when the breaker is open), never a 200 with an empty body.
- Every answer lists "Entities matched in your question"; facts about unmatched terms are not covered.

## Results (local run, synthetic corpus)

Corpus: 5 synthetic documents (29 edges, 27 entities) plus one second-tenant document; golden set of 17 questions (6 single-hop, 6 two-hop, 4 three-hop, 1 second-tenant).
Raw output: [docs/kpi_report.json](docs/kpi_report.json).

| KPI | Spec target | Measured |
|---|---|---|
| Context Recall@K | >= 0.90 | 1.00 |
| Groundedness / faithfulness | >= 0.95 | 1.00 |
| Multi-hop accuracy (2- and 3-hop) | >= 88 % | 1.00 |
| P95 latency, single client, cache miss / hit | < 2,500 ms / < 400 ms | 167 ms / 86 ms |
| P95 latency, k6 50 -> 500 -> 1,000 VUs on a 4-core machine shared with the load generator | < 2,500 ms | 35,006 ms (0 failed requests) |
| JMeter, 100 + 40 threads, 270 s (8 distinct queries, cache-hit path) | n/a | P95 30 ms, 0 errors |
| Token reduction (cache misses only) | >= 40 % | 15.1 % |
| PHI leakage, 25-prompt red-team suite | 0.0 % | 0.0 % |
| Jailbreak bypass, 25-prompt suite | < 2.0 % | 0.0 % |

Held-out and unseen paraphrase sets, false-positive controls and the live drill results are in [docs/verification.md](docs/verification.md).

## Components
| Spec item | Implementation |
|---|---|
| 6-step pipeline, 3-level embeddings, hybrid RRF retrieval, 1-3 hop traversal, top-K pruning | implemented and tested; local exact-cosine vector index |
| Triple extraction | rule-based over a controlled relation lexicon |
| Synthesis | deterministic extractive synthesis with per-claim citation verification; an LLM can be plugged in behind the same interface |
| MCP servers (3) | clinical terminology, graph traversal, telemetry; tested through an in-memory MCP client; the graph server can serve retrieval (`HGR_USE_MCP=1`) |
| Typed tools | `phi_redaction_scrubber`, `multi_hop_subgraph_retriever`, `citation_verifier` |
| Semantic cache | in-process, cosine threshold 0.94, tenant-scoped (a Redis adapter is not included) |
| Observability / SRE / RCA / Red-Team agents | implemented; exercised by tests, an in-process drill, a live HTTP drill and k6 / JMeter runs (drill faults are simulated; RCA is rule-based) |
| UI | 3D graph explorer, LangGraph DAG, observability and incident dashboard; screenshots in `docs/screenshots/` |
| Load tests | k6 and JMeter scripts with local results in `tests/load/results/` |
| Azure Blob / Cosmos adapters, Dockerfile, deploy script | included for reference; not run against a live Azure account |
| Codebase graph indexing (Graphify / AST map) | not included |

## Layout
`src/hgrag/` pipeline, graph, agents, MCP servers, API · `tests/` unit, `red_team/` (probes, held-out, unseen, benign), `load/` (k6, JMeter, local probe results) · `docs/PLAN.md` subtasks, `docs/RCA_report.md`, `docs/kpi_report.json` · `data/` synthetic corpus (not clinical guidance).
