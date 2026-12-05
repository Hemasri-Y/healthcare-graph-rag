"""Live incident drill over HTTP against a server started with HGR_ENABLE_FAULTS=1 (never enable that in a shared
deployment). Faults are SIMULATED (injected exceptions); the SRE reactions, status codes, incidents and RCA reports
are real behaviour of the running service.   python scripts/live_drill.py --base http://127.0.0.1:8002"""
import argparse, itertools, sys, time
import httpx

ap = argparse.ArgumentParser(); ap.add_argument("--base", default="http://127.0.0.1:8002"); a = ap.parse_args()
c = httpx.Client(base_url=a.base, timeout=60)
res = []
def check(name, cond, detail=""):
    res.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else "")); return bool(cond)

# many *distinct* questions (the semantic cache would otherwise absorb them and the faults would never be reached)
drugs = ["clarithromycin", "simvastatin", "atorvastatin", "warfarin", "fluconazole", "apixaban", "metformin"]
tmpl = ["Does {a} interact with {b}?", "What enzyme is shared by {a} and {b}?", "Is there a policy that covers {a} or {b}?",
        "Compare the safety warnings of {a} versus {b}", "Which conditions are linked to {a} and {b}?", "Summarise the risks of combining {a} with {b}"]
pairs = itertools.cycle([(t.format(a=x, b=y)) for t in tmpl for x in drugs for y in drugs if x != y])
nxt = lambda: next(pairs)
def ask(): return c.post("/query", json={"query": nxt()})
def faults(clear=True, **kw):
    if clear: c.delete("/admin/faults")
    if kw: assert c.post("/admin/faults", json=kw).status_code == 200
def sre(): return c.get("/health").json()["sre"]

assert c.get("/health").status_code == 200
print("== A. baseline"); r = [ask() for _ in range(12)]
check("12 distinct queries -> all 200 / status ok", all(x.status_code == 200 and x.json()["status"] == "ok" for x in r), [x.status_code for x in r])

print("== B. LLM 429 storm on the primary route")
faults(stage="synthesize", kind="http_429", when="primary_route")
codes, got = [], []
for _ in range(14):
    x = ask(); codes.append(x.status_code); got.append(x)
check("first failures surface as 502 (not 200-with-empty-answer)", 502 in codes and all(g.json().get("detail", {}).get("error") == "http_429" for g in got if g.status_code == 502), codes)
check("SRE switched to the fallback route", sre()["route"] == "fallback", sre())
fb = [g.json() for g in got if g.status_code == 200 and not g.json()["cache_hit"]]   # cache hits legitimately bypass the faulty path
check("fallback answers are flagged degraded with a reason, still cited, and truncated to <= 3 citations",
      fb and all(f["status"] == "degraded" and "fallback_route" in f["degraded_reasons"] and 0 < len(f["citations"]) <= 3 for f in fb), fb[:1])
inc = c.get("/incidents").json()
check("RATE_LIMIT incident raised", any(i["kind"] == "RATE_LIMIT" for i in inc), [i["kind"] for i in inc])

print("== C. recovery")
faults()
for _ in range(60): ask()
check("429s age out of the window -> primary route restored", sre()["route"] == "primary", sre())
check("answers are ok again", ask().json()["status"] == "ok")

print("== D. MCP outage -> circuit breaker")
faults(stage="retrieve", kind="mcp_timeout")
codes = [ask().status_code for _ in range(12)]
check("errors then fail-fast 503s once the breaker opens", 502 in codes and 503 in codes, codes)
check("/health reports degraded with circuit open", c.get("/health").json()["status"] == "degraded" and sre()["circuit"] == "open", sre())
t0 = time.time(); ff = c.post("/query", json={"query": nxt()})
check("open breaker fails fast (< 200 ms, no pipeline work)", ff.status_code == 503 and (time.time() - t0) < 0.2, (ff.status_code, time.time() - t0))
faults(); time.sleep(11)   # cooldown 10 s
probe = ask()
check("half-open probe succeeds and closes the breaker", probe.status_code == 200 and sre()["circuit"] == "closed", (probe.status_code, sre()))

print("== E. incidents and RCA reports")
inc = c.get("/incidents").json(); kinds = {i["kind"] for i in inc}
check("RATE_LIMIT and CIRCUIT_OPEN incidents recorded", {"RATE_LIMIT", "CIRCUIT_OPEN"} <= kinds, kinds)
for kind, must in (("RATE_LIMIT", "rate limiting"), ("CIRCUIT_OPEN", "MCP tool-server timeout")):
    i = next(x for x in inc if x["kind"] == kind); body = c.get("/incidents/" + i["report"].split("/")[-1]).text
    check(f"{kind} RCA report names the right cause and has remediation + evidence", must in body and "Recommended remediation" in body and "Evidence (trace ids)" in body, body[:200])
tr = c.get("/traces", params={"n": 500}).json()
check("traces carry error_type, stages and degraded_reasons", any(t.get("error_type") == "mcp_timeout" for t in tr) and any(t.get("degraded_reasons") for t in tr))
faults()
print(f"\n{sum(res)}/{len(res)} drill checks passed"); sys.exit(0 if all(res) else 1)
