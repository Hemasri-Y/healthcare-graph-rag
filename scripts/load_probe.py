"""Local closed-loop load probe (Python threads + httpx) against a locally started uvicorn.
This is NOT a substitute for the k6/JMeter runs against Azure: it is one process on a 4-core box,
the client shares the CPU with the server, and concurrency tops out far below 1,000 VUs.
Run:  PYTHONPATH=src python scripts/load_probe.py"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
PORT = 8123
BASE = f"http://127.0.0.1:{PORT}"
QUERIES = [l for l in (ROOT / "tests/load/queries.csv").read_text().splitlines()[1:]]
STAGES = [(10, 15), (50, 15), (100, 15)]   # (concurrent clients, seconds)


def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q * len(v)))] if v else 0.0


env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "HGR_STATE_DIR": tempfile.mkdtemp(), "HGR_EMBEDDER": os.getenv("HGR_EMBEDDER", "auto")}
srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "hgrag.api:app_factory", "--factory", "--port", str(PORT), "--log-level", "warning"],
                       cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try:
            httpx.get(f"{BASE}/health", timeout=1); break
        except Exception:
            time.sleep(0.5)
    health0 = httpx.get(f"{BASE}/health").json()
    out = {"note": "local single-process probe; not k6/JMeter, not Azure", "embedder": health0["embedder"], "stages": []}
    for clients, secs in STAGES:
        lat, codes, hits, lock, stop = [], {}, [0], threading.Lock(), time.time() + secs

        def worker(i):
            n = 0
            with httpx.Client(timeout=30) as c:
                while time.time() < stop:
                    base = QUERIES[(i + n) % len(QUERIES)]
                    q = base if (n % 10) < 7 else f"{base} (case {i}-{n})"
                    t = time.perf_counter()
                    try:
                        r = c.post(f"{BASE}/query", json={"query": q}); code = r.status_code
                        hit = code == 200 and r.json().get("cache_hit")
                    except Exception:
                        code, hit = 0, False
                    ms = (time.perf_counter() - t) * 1000
                    with lock:
                        lat.append(ms); codes[code] = codes.get(code, 0) + 1; hits[0] += bool(hit)
                    n += 1
        ths = [threading.Thread(target=worker, args=(i,)) for i in range(clients)]
        [t.start() for t in ths]; [t.join() for t in ths]
        ok = codes.get(200, 0)
        out["stages"].append({"clients": clients, "seconds": secs, "requests": len(lat), "rps": round(len(lat) / secs, 1),
                              "p50_ms": round(pct(lat, .5), 1), "p95_ms": round(pct(lat, .95), 1), "p99_ms": round(pct(lat, .99), 1),
                              "status_codes": codes, "error_rate": round(1 - ok / len(lat), 4) if lat else None,
                              "cache_hit_share": round(hits[0] / max(1, ok), 3)})
        print(out["stages"][-1])
    out["sre_after"] = httpx.get(f"{BASE}/health").json()["sre"]
    out["server_summary"] = httpx.get(f"{BASE}/metrics").json()["summary"]
    (ROOT / "tests/load/results/local_probe.json").write_text(json.dumps(out, indent=1))
finally:
    srv.terminate()
