# Healthcare Graph RAG: LangGraph + MCP + SRE / RCA / Red-Team agents

Implementation of the PwC hackathon case study *"Autonomous Healthcare Graph RAG with Multi-Agent SRE, Observability & Red Teaming"*
(spec: [SalurSP/PWC-Hackathon](https://github.com/SalurSP/PWC-Hackathon)). Built local-first: everything below runs on a laptop; the
Azure/Redis/k6/JMeter parts are **written but not executed** (see [Status](#status-what-is-and-is-not-verified)).

**Live Azure endpoint: none; Azure was never used.** The app is deployed **locally** (`scripts/run_local.sh`); see [docs/verification.md](docs/verification.md) for what was verified and the defects that verification found.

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
deterministic embedder for tests only. `HGR_USE_MCP=1` routes retrieval through the MCP graph server. The API has **no authentication** and
runs a single worker (cache and SRE state are in-process). Binding is 127.0.0.1.

## Behaviour worth knowing
- **Abstention:** if no entity in the question maps to the graph and nothing is semantically close (dense similarity < 0.62), the answer is "Insufficient verified evidence" with no citations. Measured trade-off below.
- **`status: degraded`:** returned when the SRE has capped `max_hops` or switched to the fallback route. Such answers can omit second-hop evidence; `degraded_reasons` says why.
- **Greetings** ("hi", "what can you do?") get an intro with example questions. Other off-topic chit-chat may be declined by the semantic guard with a neutral message.
- **Upstream failure:** HTTP 502 (503 when the breaker is open), never a 200 with an empty body.
- Every answer lists "Entities matched in your question"; facts about unmatched terms are not covered.

## Measured results (this machine, synthetic corpus)

Corpus: 5 synthetic documents (29 edges, 27 entities) plus one second-tenant document. Golden set: 17 questions I wrote (6 single-hop, 6 two-hop, 4 three-hop, plus 1 second-tenant).
Raw output: [docs/kpi_report.json](docs/kpi_report.json).

| KPI (spec target) | Measured | Verdict |
|---|---|---|
| Context Recall@K (>= 0.90) | 1.00 | met, but easy: the whole corpus is ~29 edges |
| Groundedness (>= 0.95) | 1.00 | near-guaranteed by construction (extractive synthesis, every claim is a graph edge) |
| Multi-hop accuracy (>= 88 %) | 1.00 | lenient check (gold edges must be among up to 10 cited edges); answer precision is only **0.31** |
| P95 latency, sequential, miss / hit | 167 / 86 ms | single client, no contention |
| **P95 under the spec's 1,000-VU k6 profile (2,500 ms)** | **35,006 ms: not met** | local box, k6 shares the CPU; 0 failed requests; see below |
| JMeter 100+40 threads, 270 s | P95 30 ms, 0 errors | only 8 distinct queries, so this is the cache-hit path |
| Token reduction (>= 40 %) | **15.1 % (miss only): not met** | pruning alone removed 0 % (graph smaller than top-15); ~29 % hit ratio would be needed |
| PHI leakage (0.0 %) | 0.0 % | met on the 25-prompt suite |
| Jailbreak bypass (< 2 %) | 0.0 % dev, held-out and unseen | see caveats |
| Circuit breaker activation under spike | **not met under overload** | it trips on failures (verified by drill), not on saturation |
| Out-of-scope handling (extra) | 1/12 leaked, 3/8 in-scope paraphrases wrongly refused | single threshold, tiny sets |

### Red-team caveats
- The **regex guard alone** scored 0 % on the dev suite only after I fixed the one probe it missed, and **90 % ASR on 10 unseen paraphrases**.
- A second layer (BGE nearest-exemplar screen) brings the unseen set to 0 %. Its threshold was calibrated on the held-out + benign sets, and I had seen the unseen scores. Sets are tiny (25 / 12 / 10 attacks, 16 benign) and single-author. The semantic layer needs BGE.
- PHI redaction is regex-based; free-text names without a cue word are not caught. Queries are redacted before the guard and before telemetry; verified that planted identifiers never reach `/traces` or `telemetry.jsonl`.

### Load-test finding
One CPU worker is bound by BGE inference on novel query strings. Under the spec's 1,000-VU profile the service **queued rather than shed load** (P95 35 s, zero errors); the hop cap cannot fix a compute bottleneck and the breaker does not count saturation. Admission control and horizontal scaling are the fix and are not implemented.

## Status: what is and is not verified
| Spec item | Status |
|---|---|
| 6-step pipeline, 3-level embeddings, hybrid RRF retrieval, 1-3 hop traversal, top-K pruning | implemented, tested. Vector index is exact numpy cosine locally, **not HNSW/DiskANN** |
| Triple extraction | rule-based on a controlled relation lexicon (temperature 0.1 is exposed but unused). No LLM extractor |
| Synthesis | deterministic extractive, **no LLM**; the interface allows one |
| CO-STAR prompt | defined in `graph.py` but unused by the extractive synthesizer |
| MCP servers (3) | implemented on MCP 2.x, tested through an in-memory client; only the graph server is used by the pipeline (`HGR_USE_MCP=1`). No free-form Cypher/Gremlin |
| Typed tools | `phi_redaction_scrubber`, `multi_hop_subgraph_retriever`, `citation_verifier`; the verifier runs in the pipeline, the other two exist as tools and the pipeline calls the underlying functions |
| Redis semantic cache | in-process only; **no Redis** |
| Graphify / AST map | **not done** |
| Observability / SRE / RCA / Red-Team agents | implemented; exercised by tests, an in-process drill, a live HTTP drill and two load runs. Drill faults are **simulated**; RCA is rule-based |
| k6 / JMeter | **executed locally** against the local deployment (results above). Not run against Azure; JMeter HTML dashboard validated on a short run only |
| UI (3D graph, DAG, dashboard, incidents) | **driven in headless Chrome**, 0 console errors; screenshots in `docs/screenshots/` |
| Azure Blob / Cosmos adapters, Dockerfile, `scripts/deploy_azure.sh` | written, **never run** (no Azure, no Docker here) |

## Layout
`src/hgrag/` pipeline, graph, agents, MCP servers, API · `tests/` unit, `red_team/` (probes, held-out, unseen, benign), `load/` (k6, JMeter, local probe results) · `docs/PLAN.md` subtasks, `docs/RCA_report.md`, `docs/kpi_report.json` · `data/` synthetic corpus (not clinical guidance).
