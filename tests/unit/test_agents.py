import time

from hgrag.agents.observability import TelemetryStore, percentile
from hgrag.agents.rca import generate_rca
from hgrag.agents.sre import SREAgent, SREConfig


def rec(i, status="ok", ms=100.0, err=None, stages=None):
    return {"trace_id": f"t{i}", "status": status, "total_ms": ms, "error_type": err,
            "stages": stages or {"retrieve": ms / 2, "synthesize": ms / 2}, "faithfulness": 1.0}


def test_percentile():
    assert percentile([1, 2, 3, 4, 100], 0.95) > 4 and percentile([], 0.5) == 0.0


def test_async_sink_writes_jsonl(tmp_path):
    s = TelemetryStore(tmp_path / "t.jsonl")
    for i in range(5):
        s.emit(rec(i))
    s.flush()
    assert len((tmp_path / "t.jsonl").read_text().splitlines()) == 5
    assert s.summary()["ok"] == 5


def test_latency_throttles_hops_then_recovers():
    sre = SREAgent(SREConfig(p95_budget_ms=500, min_samples=5, window=10))
    for i in range(6):
        sre.observe(rec(i, ms=900))
    assert sre.plan().max_hops_cap == 1
    for i in range(10):
        sre.observe(rec(i, ms=50))
    assert sre.plan().max_hops_cap is None


def test_429_routes_to_fallback():
    sre = SREAgent(SREConfig(rate_limit_threshold=3))
    kinds = [a.kind for i in range(3) for a in sre.observe(rec(i, "error", 30, "http_429"))]
    assert "RATE_LIMIT" in kinds and sre.plan().route == "fallback"


def test_breaker_open_halfopen_close():
    t = [0.0]
    sre = SREAgent(SREConfig(breaker_failures=3, breaker_cooldown_s=5), clock=lambda: t[0])
    for i in range(3):
        sre.observe(rec(i, "error", 10, "boom"))
    assert not sre.plan().allow                      # open: fail fast
    t[0] = 6
    assert sre.plan().allow                          # half-open: one probe
    assert not sre.plan().allow                      # second concurrent request is refused
    alerts = sre.observe(rec(9, "ok", 10))
    assert [a.kind for a in alerts] == ["CIRCUIT_CLOSED"] and sre.plan().allow


def test_rca_names_dominant_error_and_stage():
    rows = [rec(i) for i in range(20)] + [rec(20 + i, "error", 400, "http_429", {"retrieve": 5, "synthesize": 395}) for i in range(6)]
    sre = SREAgent()
    alert = type("A", (), dict(kind="RATE_LIMIT", severity="warning", detail="x", ts=time.time()))()
    md = generate_rca(alert, rows, sre.status())
    assert "rate limiting" in md and "synthesize" in md and "t20" in md


def test_hop_cap_expires_after_ttl_even_without_traffic():
    t = [0.0]
    sre = SREAgent(SREConfig(p95_budget_ms=500, min_samples=5, window=10, hop_cap_ttl_s=30), clock=lambda: t[0])
    for i in range(6):
        sre.observe(rec(i, ms=900))
    assert sre.status()["hop_cap"] == 1
    t[0] = 29
    assert sre.plan().max_hops_cap == 1
    t[0] = 31                                   # no traffic in between: expiry must not depend on new requests
    assert sre.status()["hop_cap"] is None and sre.plan().max_hops_cap is None
    assert sre.observe(rec(99, ms=900)) == []   # one slow request does not instantly re-trigger from stale samples
