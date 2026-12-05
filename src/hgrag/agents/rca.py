"""RCA agent: rule-based correlation of an SRE alert with recent telemetry -> markdown report.
No LLM is involved; the 'probable cause' is a ranked heuristic, and the report says so."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from statistics import mean

from .observability import percentile

_CAUSES = {
    "http_429": ("LLM provider rate limiting on the primary route (HTTP 429)", "synthesize",
                 ["Request a higher TPM/RPM quota or spread across deployments",
                  "Keep fallback routing enabled; add exponential back-off with jitter",
                  "Raise semantic-cache hit rate so fewer requests reach the LLM"]),
    "cosmos_throttle": ("Cosmos DB RU/s exhaustion on graph traversal (HTTP 429 / 16500)", "retrieve",
                        ["Enable autoscale RU/s or raise the provisioned ceiling",
                         "Keep max_hops throttled at 1 while the spike lasts",
                         "Check the partition key distribution (hospital_tenant_id hot partition?)"]),
    "mcp_timeout": ("MCP tool-server timeout", "retrieve",
                    ["Inspect the MCP server logs and its upstream dependency",
                     "Lower per-call timeout and add a circuit breaker per connector"]),
}


def _stage_means(rows: list[dict]) -> dict[str, float]:
    acc: dict[str, list[float]] = {}
    for r in rows:
        for k, v in (r.get("stages") or {}).items():
            acc.setdefault(k, []).append(v)
    return {k: mean(v) for k, v in acc.items()}


def generate_rca(alert, rows: list[dict], sre_status: dict, baseline_n: int = 20, incident_n: int = 30) -> str:
    """alert: object with .kind/.severity/.detail/.ts ; rows: telemetry records, oldest first."""
    served = [r for r in rows if r.get("status") in ("ok", "degraded", "error")]
    recent = served[-incident_n:]
    first_bad = next((i for i, r in enumerate(recent) if r.get("status") == "error"), None)
    if first_bad is None:                         # latency-type alert: split the recent window in half
        first_bad = len(recent) // 2
    inc = recent[first_bad:]
    base = served[: len(served) - len(recent) + first_bad][-baseline_n:]   # strictly before the incident window
    failed = [r for r in inc if r.get("status") == "error"]
    errs = Counter(r.get("error_type") for r in failed)
    top_err, top_n = (errs.most_common(1)[0] if errs else (None, 0))
    sb, si = _stage_means(base), _stage_means(inc)
    deltas = sorted(((si.get(k, 0) - sb.get(k, 0), k) for k in si), reverse=True)
    slow_stage = deltas[0][1] if deltas and deltas[0][0] > 0 else None
    p95_b, p95_i = percentile([r["total_ms"] for r in base], 0.95), percentile([r["total_ms"] for r in inc], 0.95)
    faith = [r["faithfulness"] for r in inc if isinstance(r.get("faithfulness"), (int, float))]

    if top_err in _CAUSES:
        cause, stage, fixes = _CAUSES[top_err]
        confidence = "high" if top_n >= 3 else "medium"
    elif slow_stage:
        cause, stage = f"Latency regression concentrated in the '{slow_stage}' stage", slow_stage
        fixes = [f"Profile the '{slow_stage}' stage (query plan / dependency latency)", "Scale out or warm caches ahead of the spike"]
        confidence = "medium"
    else:
        cause, stage, fixes, confidence = "No dominant cause found in telemetry window", "n/a", ["Collect more telemetry"], "low"

    ts = datetime.fromtimestamp(alert.ts, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    L = [f"# Root Cause Analysis: {alert.kind}", "",
         f"- **Triggered:** {ts}", f"- **Severity:** {alert.severity}", f"- **SRE alert:** {alert.detail}",
         f"- **Method:** rule-based correlation of telemetry (no LLM). Confidence in the probable cause: **{confidence}**.", "",
         "## Impact", "",
         f"- Requests in incident window: {len(inc)}; failed: {len(failed)} ({100 * len(failed) / max(1, len(inc)):.0f}%)",
         f"- P95 latency: baseline {p95_b:.0f} ms -> incident {p95_i:.0f} ms",
         f"- Error types: {dict(errs) or 'none'}",
         f"- Rolling faithfulness in window: {mean(faith):.3f}" if faith else "- Rolling faithfulness: n/a",
         "", "## Stage latency (mean ms)", "", "| stage | baseline | incident | delta |", "|---|---|---|---|"]
    for k in sorted(set(sb) | set(si)):
        L.append(f"| {k} | {sb.get(k, 0):.1f} | {si.get(k, 0):.1f} | {si.get(k, 0) - sb.get(k, 0):+.1f} |")
    L += ["", "## Probable root cause", "", f"{cause} (stage: `{stage}`).", "",
          "## Automatic mitigations applied by the SRE agent", "",
          f"- circuit: `{sre_status['circuit']}`, route: `{sre_status['route']}`, hop cap: `{sre_status['hop_cap']}` ({sre_status['hop_cap_reason']})",
          "", "## Recommended remediation", ""]
    L += [f"{i}. {f}" for i, f in enumerate(fixes, 1)]
    L += ["", "## Evidence (trace ids)", ""]
    L += [f"- `{r['trace_id']}` {r.get('status')} {r.get('error_type') or ''} {r['total_ms']:.0f} ms" for r in (failed or sorted(inc, key=lambda r: -r['total_ms']))[:8]]
    return "\n".join(L) + "\n"
