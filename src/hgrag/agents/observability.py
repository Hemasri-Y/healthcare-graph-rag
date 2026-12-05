"""Observability agent: structured JSON traces for every query, written asynchronously.

TelemetryStore keeps a ring buffer (served to the dashboard, SRE, RCA and the telemetry MCP
server) and a background thread appends JSONL. An Azure Monitor / Cosmos sink would implement
the same `write(record)` interface (not exercised here)."""
from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque
from pathlib import Path
from statistics import mean


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


class TelemetryStore:
    def __init__(self, path: str | Path | None = None, capacity: int = 5000):
        self.buf: deque[dict] = deque(maxlen=capacity)
        self.incidents: list[dict] = []
        self.lock = threading.Lock()
        self.path = Path(path) if path else None
        self.q: queue.Queue = queue.Queue()
        self._t: threading.Thread | None = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._t = threading.Thread(target=self._writer, daemon=True)
            self._t.start()

    # -- write path (non-blocking for the request) ------------------------------------
    def emit(self, record: dict):
        record.setdefault("ts", time.time())
        with self.lock:
            self.buf.append(record)
        if self._t:
            self.q.put(record)

    def _writer(self):
        while True:
            rec = self.q.get()
            if rec is None:
                self.q.task_done()
                return
            with self.path.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            self.q.task_done()

    def flush(self):
        if self._t:
            self.q.join()

    def reset(self):
        with self.lock:
            self.buf.clear()
            self.incidents.clear()

    def add_incident(self, incident: dict):
        with self.lock:
            self.incidents.append(incident)

    # -- read path ----------------------------------------------------------------------
    def recent(self, n: int = 50, tenant: str | None = None, status: str | None = None) -> list[dict]:
        with self.lock:
            rows = list(self.buf)
        if tenant:
            rows = [r for r in rows if r.get("tenant") == tenant]
        if status:
            rows = [r for r in rows if r.get("status") == status]
        return rows[-n:]

    def rolling(self, field: str, n: int = 50) -> float | None:
        vals = [r[field] for r in self.recent(n) if isinstance(r.get(field), (int, float))]
        return mean(vals) if vals else None

    def summary(self, n: int = 200) -> dict:
        rows = self.recent(n)
        served = [r for r in rows if r.get("status") in ("ok", "degraded")]
        lat = [r["total_ms"] for r in served]
        miss = [r["total_ms"] for r in served if not r.get("cache_hit")]
        hit = [r["total_ms"] for r in served if r.get("cache_hit")]
        saved = sum(r.get("tokens", {}).get("saved", 0) for r in served)
        base = sum(r.get("tokens", {}).get("baseline", 0) for r in served)
        return {
            "n": len(rows), "ok": sum(r["status"] == "ok" for r in rows),
            "blocked": sum(r["status"] == "blocked" for r in rows),
            "errors": sum(r["status"] == "error" for r in rows),
            "degraded": sum(r["status"] == "degraded" for r in rows),
            "p50_ms": percentile(lat, 0.5), "p95_ms": percentile(lat, 0.95),
            "p95_cache_miss_ms": percentile(miss, 0.95), "p95_cache_hit_ms": percentile(hit, 0.95),
            "cache_hit_ratio": (len(hit) / len(served)) if served else 0.0,
            "token_reduction_pct": (100.0 * saved / base) if base else 0.0,
            "rolling_faithfulness": self.rolling("faithfulness"),
            "rolling_recall_proxy": self.rolling("recall_proxy"),
            "incidents": len(self.incidents),
        }
