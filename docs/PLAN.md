# Implementation plan: subtasks, steps, acceptance

Mapped to the hackathon spec (PwC Healthcare Graph RAG, 5 phases). Status is updated as work lands.

| # | Subtask | Steps | Acceptance check | Status |
|---|---------|-------|------------------|--------|
| S1 | Ingestion (spec steps 1-3) | loaders for md/json(FHIR)/pdf/docx -> section-aware chunker (500/50, headers kept, chunk<->entity pointers) -> ontology-based canonical resolver -> rule-based triple extractor | unit tests: overlap/size, brand->generic resolution, ICD-10 lookup, no unresolved entities in corpus | done |
| S2 | Embeddings + hybrid index (steps 4-5) | 3-level embeddings (entity / community / chunk) -> property graph -> vector index -> RRF entry points -> 1-3 hop BFS -> top-K edge pruning | unit tests: seeds found, 2-hop path surfaced, pruning cap respected | done |
| S3 | Persistence + tenancy (step 6) | blob + adjacency stores partitioned by tenant -> tenant registry -> second tenant | test: tenant B never sees tenant A edges | done |
| S4 | Typed tools + PHI | phi scrubber, subgraph retriever tool, citation verifier | tests: redaction, mutated-relation claim rejected | done |
| S5 | Token optimization | semantic cache (0.94) -> pruning telemetry -> baseline vs optimized token accounting | test: paraphrase hit, other tenant miss; reduction % logged | done |
| S6 | MCP servers | terminology / cosmos-graph / telemetry servers (MCP 2.x MCPServer) -> in-memory client | test: MCP result == in-process result | done |
| S7 | Red Team agent | guard (injection, jailbreak, PHI-extraction, diagnosis/prescription) -> 25-probe suite + held-out paraphrases + benign controls -> ASR / precision report | `python -m hgrag.agents.redteam` prints measured ASR | done |
| S8 | LangGraph workflow | CO-STAR prompt -> state graph guard/cache/retrieve/synthesize/verify/observe/sre/rca -> deterministic synthesizer | end-to-end query test with citations | done |
| S9 | Observability, SRE, RCA | JSON traces (async sink) -> SRE (p95, 429, throttling, hop throttle, fallback, circuit breaker) -> RCA markdown | fault drill trips breaker and emits RCA | done |
| S10 | API + UI | FastAPI /query /health /metrics /graph -> static page: graph explorer, DAG, dashboard | TestClient + manual curl | done |
| S11 | KPI harness | golden set (single/multi-hop) -> recall@K, groundedness, multi-hop accuracy, token reduction, P95, ASR | measured table, no asserted numbers | done |
| S12 | Load + incident drill | k6 + JMeter scripts -> local Python load probe -> fault drill -> docs/RCA_report.md | k6 spec profile, JMeter plan, local probe and drills executed against the local deployment | done |
| S13 | Packaging + audit | Dockerfile, Azure deploy script, README + diagrams, verification summary, final commit | clean-clone `pytest` passes | done |

Not exercised (no Azure account, Docker or Redis on the build machine): Azure deployment and live URLs, Docker image build, Redis cache.
