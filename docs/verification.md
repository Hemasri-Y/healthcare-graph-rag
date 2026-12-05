# Verification report (2026-12-05)

Everything here was run on one 4-core Linux box (Python 3.14, CPU torch, real `BAAI/bge-base-en-v1.5`), against a **local**
deployment (`scripts/run_local.sh`, one uvicorn worker on 127.0.0.1:8000). Nothing was run on Azure.

## What was run

| Layer | Command | Result |
|---|---|---|
| Clean install | fresh `.venv` from `requirements.txt` (versions frozen in `requirements.lock`) | installs; full suite passes inside it |
| Unit / integration tests | `pytest` (76 tests, incl. 13 that need BGE; 63 run offline with `-m "not slow"`) | 76 passed |
| Live black-box suite | `scripts/verify_live.py` against the running server | 28/28 on the final code, 4 consecutive runs (earlier runs found the defects listed below) |
| Live incident drill | `scripts/live_drill.py` against a second instance with fault injection on | 15/15 |
| Browser | `scripts/ui_check.js` (puppeteer-core + system Chrome 154, headless) | all 4 tabs + incident panel driven; 0 console / page errors; screenshots in `docs/screenshots/` |
| k6 v2.4.0 | spec profile 50 -> 500 -> 1000 VUs, 8 min | **latency threshold failed** (below) |
| JMeter 5.6.3 | sustained 100 threads + endurance 40 threads, 270 s | 17,972 samples, 0 errors (cache-hit path only, below) |
| KPI harness | `python -m hgrag.eval --embedder bge` | `docs/kpi_report.json` |

k6 and JMeter were downloaded from their official release URLs and checked against the published SHA checksums (integrity only,
the checksum files come from the same origin; PGP signatures were not verified).

## Defects found by this verification (all fixed, each has a regression test)

1. **Off-topic questions got confident, cited, wrong answers.** "What is the capital of France?" returned 10 warfarin/apixaban
   citations; so did "Does aspirin interact with ibuprofen?". Now the system abstains when no query entity links to the graph
   and the best dense similarity is below 0.62. Threshold measured on one set, then scored on fresh sets: **1 of 12**
   unanswerable questions still leaked ("What is the ICD-10 code for asthma?") and **3 of 8** in-scope paraphrases without a
   recognisable entity were wrongly refused. It fails towards refusing more often than towards leaking, but it is a single
   threshold on tiny sets.
2. **Upstream failures were returned as HTTP 200 with an empty answer** (k6 would have counted them as successes). Now 502, or 503 when the breaker is open.
3. **SRE agent observed the wrong request under concurrency** (it read "the last telemetry record", not its own). Now it receives its own record.
4. **Silent degradation + stuck throttle.** Under load the SRE caps `max_hops` at 1, which drops the 2nd-hop evidence
   (e.g. the policy -> diagnosis edge), but answers were still `status: ok`. They are now `status: degraded` with `degraded_reasons`
   and a banner in the answer. The cap also never cleared without traffic; it now expires after 30 s.
   (Found because 3 golden questions failed once, intermittently, in `verify_live`; telemetry showed 87 requests served at 1 hop.)
5. **3D graph crashed the draw loop** (`arc` with a negative radius) the first time it was opened in a real browser; layout also
   collapsed the connected part into a pile. Fixed; the earlier "JS syntax OK" check could not have found this.
6. Injecting a serving embedder into a graph indexed with a different model silently broke retrieval (384 vs 768 dims); now only same-model injection is allowed.
7. Cache-hit responses lost the `matched` entities; `/favicon.ico` 404; blank / control-character-only queries were accepted.
8. **Greetings were refused** (found by you, not by my tests: "hi" returned "refused by the clinical safety guard"). The semantic red-team layer scores generic
   chit-chat at ~0.60 similarity to its attack exemplars, which is its block threshold, and my benign controls were all clinical questions so I never measured this.
   No threshold separates chit-chat from paraphrased attacks. Fix: greetings / "what can you do" get an intro (cannot smuggle an attack: the shortcut is an exact-match
   regex, tested); remaining refusals use neutral wording. **Still blocked by the semantic layer:** other generic chit-chat such as "Tell me a joke" or "How many beds does the hospital have?".
9. Two flaws in **my own checks** (a tenant-isolation assertion that ignored a legitimate cache hit; a drill assertion counting a pre-fault cache hit). Corrected, not the product.

## Load results (local box; the load generator shares the 4 cores with the server)

**k6, spec profile** (`tests/load/results/k6_summary.json`, `k6_stdout.txt`): 14,252 requests, 29 req/s, **P95 35.0 s** (target 2.5 s),
0 failed requests, 0 5xx, no tracebacks. 15 `LATENCY_P95` incidents and RCA reports were generated, `max_hops` was capped, 92 % of
answers were flagged `degraded`. The **circuit breaker never opened**. **Thresholds failed** (k6 exit code 99).

Why: the server is a single worker whose cost per novel query is one BGE forward pass (serialised), and k6 itself competes for the CPU.
Under overload the service **queues instead of shedding load**: requests wait ~20-35 s but all succeed. The hop cap cannot help because
graph traversal is not the bottleneck, and the breaker counts failures, not saturation. So the spec's "circuit-breaker activation under spike
loads" is **not met**; the fix would be admission control (bounded concurrency, 503 + `Retry-After`, a saturation alert) plus horizontal
scaling. Not implemented, because it trades a latency target against the spec's error-rate target and needs a decision.

**JMeter** (`tests/load/results/jmeter_summary.json`): 17,972 samples in 270 s, 0 errors, `POST /query` mean 13 ms / P95 30 ms / max 435 ms at ~67 req/s.
The CSV has only 8 distinct queries, so ~99.9 % were cache hits: this validates the plan, the assertions and the hit path, **not** miss performance and
not Azure autoscaling / Cosmos RU stability / Redis (none exist here). The endurance leg was 4.5 min, not an hour.

## Known gaps after verification
- Azure Blob/Cosmos adapters, Docker image, Redis cache and the Azure deploy script remain **never executed**.
- No authentication on the API; `/admin/faults` exists only if `HGR_ENABLE_FAULTS=1`.
- State (cache, SRE, telemetry buffer) is per-process, so the service must run with one worker.
- Synthesis is extractive, not an LLM. The spec's token-reduction (15 % measured vs 40 %) and 1,000-VU latency targets are not met on this hardware.
- Red-team sets are small and written by one author; "0 % bypass" is not a guarantee.
- Only Python 3.14 was available, so the declared `>=3.11` support is untested.
- The Graphify / AST-map token mechanism was not built.
