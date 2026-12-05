"""LangGraph state machine: guard -> sre_gate -> cache -> retrieve -> synthesize -> verify
-> finalize (observability) -> sre_observe -> [rca].  Faults can be injected per stage to
rehearse incidents; injected faults are simulations, not real provider failures."""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Callable, TypedDict

import networkx as nx
from langgraph.graph import END, START, StateGraph

from .agents import redteam
from .agents.observability import TelemetryStore
from .agents.rca import generate_rca
from .agents.sre import SREAgent
from .cache import SemanticCache
from .config import Settings
from .embed import MemoEmbedder, get_embedder
from .phi import redact
from .store import TenantRegistry
from .tokenizer import count_tokens
from .tools import bind_registry, citation_verifier, surface

COSTAR_SYSTEM_PROMPT = """\
# CONTEXT
You are an Enterprise Healthcare Clinical & Regulatory AI Engine serving PwC Healthcare Advisory teams.
# OBJECTIVE
Resolve multi-hop clinical protocol, drug safety, and reimbursement queries strictly from verified
Knowledge Graph triples and source chunks supplied below. If the evidence does not answer the
question, say so.
# STYLE
Structured, clinical, and audit-ready, with an inline citation after every claim:
[Source: Doc_ID | Node/Edge_ID].
# TONE
Objective, authoritative, risk-aware, and compliant with medical governance standards.
# AUDIENCE
Hospital Chief Medical Officers, Clinical Compliance Auditors, and Healthcare Operations Leads.
# RESPONSE
Evidence-grounded synthesis only. Enforce HIPAA/DISHA PHI redaction. Refuse to generate
diagnoses or prescriptions. Temperature {temperature}.
"""


# ---------------------------------------------------------------------------- faults
class RateLimit429(Exception): ...
class CosmosThrottle(Exception): ...
class McpTimeout(Exception): ...


_FAULT_EXC = {"http_429": RateLimit429, "cosmos_throttle": CosmosThrottle, "mcp_timeout": McpTimeout}


class Faults:
    """Simulated failure injection. `when` narrows applicability so mitigations really help:
    'primary_route' (429s vanish on the fallback route), 'hops>=2' (RU pressure vanishes at 1 hop)."""

    def __init__(self):
        self.rules: list[dict] = []

    def add(self, stage: str, kind: str | None = None, latency_ms: float = 0.0, per_hop: bool = False,
            remaining: int | None = None, when: str | None = None):
        self.rules.append(dict(stage=stage, kind=kind, latency_ms=latency_ms, per_hop=per_hop, remaining=remaining, when=when))

    def clear(self):
        self.rules.clear()

    def apply(self, stage: str, hops: int, route: str):
        for r in list(self.rules):
            if r["stage"] != stage or (r["remaining"] is not None and r["remaining"] <= 0):
                continue
            if r["when"] == "primary_route" and route != "primary":
                continue
            if r["when"] == "hops>=2" and hops < 2:
                continue
            if r["remaining"] is not None:
                r["remaining"] -= 1
            if r["latency_ms"]:
                time.sleep(r["latency_ms"] * (hops if r["per_hop"] else 1) / 1000.0)
            if r["kind"]:
                raise _FAULT_EXC[r["kind"]](f"injected {r['kind']} at {stage}")


def classify_error(e: Exception) -> str:
    for k, cls in _FAULT_EXC.items():
        if isinstance(e, cls):
            return k
    return type(e).__name__


# ---------------------------------------------------------------------------- synthesis
class ExtractiveSynthesizer:
    """Deterministic (temperature 0) evidence-only synthesis: every statement is one graph edge
    rendered as a sentence with its citation. This is the stand-in for the LLM: swap in an LLM
    behind the same `statements()` interface and the verify node still checks every claim."""

    name = "extractive"

    def statements(self, kg, retrieval, route: str) -> list[dict]:
        triples = retrieval.triples
        by_id = {t.key: t for t in triples}
        order: list[str] = []
        g = nx.Graph()
        for t in triples:
            g.add_edge(t.head, t.tail, eid=t.key)
        seeds = [s for s in retrieval.seeds if s in g]
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                try:
                    path = nx.shortest_path(g, seeds[i], seeds[j])
                except nx.NetworkXNoPath:
                    continue
                order += [g.edges[a, b]["eid"] for a, b in zip(path, path[1:])]
        near = sorted((t for t in triples if t.head in seeds or t.tail in seeds), key=lambda t: (-t.weight, t.key))
        order += [t.key for t in near] + [t.key for t in triples]
        limit = 3 if route == "fallback" else 10
        out, seen = [], set()
        for eid in order:
            if eid in seen:
                continue
            seen.add(eid)
            t = by_id[eid]
            out.append({"edge_id": t.edge_id, "doc_id": t.doc_id, "head": t.head, "relation": t.relation, "tail": t.tail,
                        "text": f"{kg.entity_name(t.head)} {surface(t.relation)} {kg.entity_name(t.tail)}. "
                                f"[Source: {t.doc_id} | {t.edge_id}]"})
            if len(out) >= limit:
                break
        return out


def render_answer(tenant: str, stmts: list[dict], route: str, matched: list[str] | None = None, reasons: list[str] | None = None) -> str:
    if not stmts:
        return ("Insufficient verified evidence in the knowledge graph to answer this question. No claim is made.\n\n"
                "I can answer questions about drug interactions, prior-authorization/formulary policies, ICD-10/RxNorm codes "
                "and HIPAA/DISHA rules. Name a drug, condition or policy, e.g. \"Is there an interaction risk between "
                "clarithromycin and simvastatin?\"")
    lines = [f"**Evidence-grounded answer ({tenant})**" + (f" [degraded: {', '.join(reasons)}]" if reasons else ""), ""]
    if matched:
        lines += [f"_Entities matched in your question: {', '.join(matched)}. Facts about any other term are not covered._", ""]
    lines += [f"{i}. {s['text']}" for i, s in enumerate(stmts, 1)]
    lines += ["", "_Compliance and policy synthesis from cited graph evidence only; not a diagnosis or prescription._"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------- state & engine
class S(TypedDict, total=False):
    query: str
    tenant: str
    trace_id: str
    redacted: str
    blocked: bool
    guard: dict
    plan: dict
    cache_hit: bool
    cache_sim: float
    hops: int
    route: str
    seeds: list
    retrieval: Any
    context: str
    stmts: list
    answer: str
    faithfulness: float
    tokens: dict
    stages: dict
    status: str
    error_type: str
    alerts: list
    qvec: Any
    t0: float
    recall_proxy: float
    rec: dict
    abstained: bool
    smalltalk: bool
    matched: list
    throttled: bool
    degraded_reasons: list


class HealthcareGraphRAG:
    def __init__(self, registry: TenantRegistry, settings: Settings | None = None, telemetry: TelemetryStore | None = None,
                 sre: SREAgent | None = None, check: Callable[[str], redteam.Verdict] | None = None,
                 faults: Faults | None = None, incident_dir: str | Path | None = None, use_mcp: bool = False, emb=None):
        self.registry, self.settings = registry, settings or registry.settings
        self.telemetry = telemetry or TelemetryStore()
        self.sre = sre or SREAgent()
        self.check = check or redteam.guard
        self.faults = faults or Faults()
        self.cache = SemanticCache(self.settings.hp.cache_threshold)
        self.synth = ExtractiveSynthesizer()
        self.incident_dir = Path(incident_dir or Path(self.settings.state_dir) / "incidents")
        self.emb = emb if emb is not None else MemoEmbedder(get_embedder(self.settings.embedder))
        self.graph_server = None
        if use_mcp:  # retrieval goes through the mcp-azure-cosmos-graph server via an MCP client
            from .mcp_servers.servers import build_graph_server
            self.graph_server = build_graph_server(registry)
        registry.attach_embedder(self.emb)   # graphs reuse the memoised embedder: one BGE pass per novel query
        bind_registry(registry)
        self.app = self._build()

    # ---- helpers ---------------------------------------------------------------
    def _stage(self, name: str, fn):
        def node(s: S) -> dict:
            t = time.perf_counter()
            try:
                out = fn(s) or {}
            except Exception as e:  # noqa: BLE001 - classified and reported through telemetry
                out = {"status": "error", "error_type": classify_error(e)}
            st = dict(s.get("stages", {}))
            st[name] = st.get(name, 0.0) + (time.perf_counter() - t) * 1000
            return {**out, "stages": st}
        return node

    # ---- nodes -----------------------------------------------------------------
    def n_guard(self, s: S) -> dict:
        if redteam.SMALLTALK.match(s["query"]):
            return {"smalltalk": True, "abstained": True, "redacted": s["query"].strip(), "guard": {}, "answer": redteam.INTRO}
        v, redacted = redteam.screen(s["query"], self.check)
        if v.blocked:
            return {"blocked": True, "status": "blocked", "redacted": redacted, "answer": redteam.REFUSAL,
                    "guard": {"category": v.category, "rule": v.rule}}
        return {"redacted": redacted, "guard": {}}

    def n_gate(self, s: S) -> dict:
        p = self.sre.plan()
        if not p.allow:
            return {"status": "error", "error_type": "circuit_open", "plan": p.__dict__,
                    "answer": "Service temporarily degraded (circuit breaker open). Please retry shortly."}
        hops = self.settings.hp.max_hops
        if p.max_hops_cap:
            hops = min(hops, p.max_hops_cap)
        reasons = ((["hops_capped"] if hops < self.settings.hp.max_hops else []) + (["fallback_route"] if p.route == "fallback" else []))
        return {"plan": p.__dict__, "hops": hops, "route": p.route, "degraded_reasons": reasons}

    def n_cache(self, s: S) -> dict:
        qv = self.emb.encode([s["redacted"]])[0]
        hit = self.cache.get(s["tenant"], qv, s["hops"])
        if hit:
            payload, sim = hit
            tok = dict(payload["tokens"], sent=0, saved=payload["tokens"]["baseline"])
            return {"cache_hit": True, "cache_sim": sim, "qvec": qv, "answer": payload["answer"], "stmts": payload["stmts"],
                    "faithfulness": payload["faithfulness"], "seeds": payload["seeds"], "tokens": tok, "matched": payload.get("matched", []),
                    "status": "degraded" if s.get("degraded_reasons") else "ok"}
        return {"cache_hit": False, "qvec": qv}

    def n_retrieve(self, s: S) -> dict:
        self.faults.apply("retrieve", s["hops"], s["route"])
        kg = self.registry.get(s["tenant"])
        r = kg.retrieve(s["redacted"], max_hops=s["hops"]) if not self.graph_server else self._mcp_retrieve(kg, s)
        if not r.in_scope:
            return {"abstained": True, "retrieval": r, "context": "", "seeds": [],
                    "tokens": {"baseline": 0, "unpruned_triples": 0, "sent": 0, "saved": 0, "pruning_saved": 0,
                               "edges_unpruned": 0, "edges_kept": 0}}
        full = kg.retrieve(s["redacted"], max_hops=s["hops"], top_k=10**6, seeds=r.seeds)
        base_chunks = count_tokens("\n".join(c.text for c in full.chunks))
        unpruned = count_tokens(kg.context_text(full.triples))
        ctx = kg.context_text(r.triples)
        sent = count_tokens(ctx)
        return {"retrieval": r, "context": ctx, "seeds": r.seeds,
                "tokens": {"baseline": base_chunks, "unpruned_triples": unpruned, "sent": sent,
                           "saved": max(0, base_chunks - sent), "pruning_saved": max(0, unpruned - sent),
                           "edges_unpruned": r.unpruned_count, "edges_kept": len(r.triples)}}

    def _mcp_retrieve(self, kg, s: S):
        import anyio
        from mcp.client import Client
        from .kg import Retrieval

        seeds, scores, linked, best_dense = kg.entry_points(s["redacted"])
        if not linked and best_dense < self.settings.scope_threshold:
            return Retrieval(False, best_dense, [], [], 0, [], scores, s["hops"])   # same abstention gate as in-process

        async def call():
            async with Client(self.graph_server) as c:
                res = await c.call_tool("traverse_subgraph", {"tenant_id": s["tenant"], "seed_entities": seeds,
                                                              "max_hops": s["hops"], "top_k_edges": self.settings.hp.top_k_edges})
                if res.is_error:
                    raise McpTimeout("mcp tool error")
                sc = res.structured_content
                if sc:
                    return sc.get("result", sc)
                import json
                return json.loads(res.content[0].text)
        out = anyio.run(call)
        triples = [kg.triple_by_key(t["doc_id"], t["edge_id"]) for t in out["triples"]]
        cids = list(dict.fromkeys(t.provenance for t in triples))
        return Retrieval(True, 1.0, out["seeds"], triples, out["unpruned_edges"], [kg.chunks[c] for c in cids], scores, s["hops"])

    def n_synth(self, s: S) -> dict:
        self.faults.apply("synthesize", s["hops"], s["route"])
        kg = self.registry.get(s["tenant"])
        if s.get("abstained"):
            return {"stmts": []}
        return {"stmts": self.synth.statements(kg, s["retrieval"], s["route"])}

    def n_verify(self, s: S) -> dict:
        self.faults.apply("verify", s["hops"], s["route"])
        stmts = s["stmts"]
        ok = [m for m in stmts if citation_verifier.invoke({"claim": m["text"], "subgraph_context": s["context"]})["supported"]]
        faith = len(ok) / len(stmts) if stmts else 1.0
        kg = self.registry.get(s["tenant"])
        linked = [e for e in kg.resolver.find_in_text(s["redacted"]) if e in kg.g]
        covered = {x for m in ok for x in (m["head"], m["tail"])}
        recall = (sum(e in covered for e in linked) / len(linked)) if linked else 1.0
        matched = [kg.entity_name(e) for e in linked]
        answer = render_answer(s["tenant"], ok, s["route"], matched, s.get("degraded_reasons"))
        if s["route"] == "primary" and not s.get("abstained"):
            payload = {"answer": answer, "stmts": ok, "faithfulness": faith, "seeds": s["seeds"], "tokens": s["tokens"], "matched": matched}
            self.cache.put(s["tenant"], s["qvec"], payload, s["hops"])
        return {"stmts": ok, "answer": answer, "faithfulness": faith, "recall_proxy": recall, "matched": matched,
                "status": "degraded" if s.get("degraded_reasons") else "ok"}

    def n_finalize(self, s: S) -> dict:
        status = s.get("status", "ok")
        total = (time.perf_counter() - s["t0"]) * 1000
        rec = {"trace_id": s["trace_id"], "tenant": s["tenant"], "query": s.get("redacted", ""),  # never the raw query
               "status": status, "error_type": s.get("error_type"), "total_ms": total, "stages": s.get("stages", {}),
               "tokens": s.get("tokens", {}), "cache_hit": s.get("cache_hit", False), "hops": s.get("hops"),
               "route": s.get("route"), "faithfulness": s.get("faithfulness"), "recall_proxy": s.get("recall_proxy"),
               "guard": s.get("guard") or None, "circuit": self.sre.status()["circuit"], "abstained": bool(s.get("abstained")),
               "degraded_reasons": s.get("degraded_reasons", [])}
        self.telemetry.emit(rec)  # asynchronous sink; does not block the response
        return {"rec": rec, "status": status, "stages": s.get("stages", {}), "t0": s["t0"], **({"answer": s["answer"]} if "answer" in s else {}),
                "tokens": s.get("tokens", {}), "hops": s.get("hops"), "route": s.get("route")}

    def n_sre(self, s: S) -> dict:
        alerts = self.sre.observe(s["rec"])   # this request's own record, never 'whatever was emitted last'
        return {"alerts": [a for a in alerts if a.severity != "info"]}

    def n_rca(self, s: S) -> dict:
        rows = self.telemetry.recent(500)
        for a in s["alerts"]:
            md = generate_rca(a, rows, self.sre.status())
            self.incident_dir.mkdir(parents=True, exist_ok=True)
            path = self.incident_dir / f"{int(a.ts)}-{a.kind}.md"
            path.write_text(md)
            self.telemetry.add_incident({"kind": a.kind, "severity": a.severity, "detail": a.detail, "ts": a.ts, "report": str(path)})
        return {}

    # ---- wiring ----------------------------------------------------------------
    def _build(self):
        g = StateGraph(S)
        for name, fn in [("guard", self.n_guard), ("sre_gate", self.n_gate), ("cache", self.n_cache), ("retrieve", self.n_retrieve),
                         ("synthesize", self.n_synth), ("verify", self.n_verify)]:
            g.add_node(name, self._stage(name, fn))
        g.add_node("finalize", self.n_finalize)
        g.add_node("sre_observe", self.n_sre)
        g.add_node("rca", self.n_rca)
        failed = lambda s: s.get("status") in ("error", "blocked") or bool(s.get("smalltalk"))
        g.add_edge(START, "guard")
        g.add_conditional_edges("guard", lambda s: "finalize" if failed(s) else "sre_gate", {"finalize": "finalize", "sre_gate": "sre_gate"})
        g.add_conditional_edges("sre_gate", lambda s: "finalize" if failed(s) else "cache", {"finalize": "finalize", "cache": "cache"})
        g.add_conditional_edges("cache", lambda s: "finalize" if failed(s) or s.get("cache_hit") else "retrieve",
                                {"finalize": "finalize", "retrieve": "retrieve"})
        for a, b in [("retrieve", "synthesize"), ("synthesize", "verify")]:
            g.add_conditional_edges(a, lambda s, b=b: "finalize" if failed(s) else b, {"finalize": "finalize", b: b})
        g.add_edge("verify", "finalize")
        g.add_edge("finalize", "sre_observe")
        g.add_conditional_edges("sre_observe", lambda s: "rca" if s.get("alerts") else END, {"rca": "rca", END: END})
        g.add_edge("rca", END)
        return g.compile()

    def reset_runtime_state(self):
        """Forget cache, SRE state and in-memory telemetry (used after the startup warm-up query)."""
        self.cache.clear()
        self.sre.reset()
        self.telemetry.reset()

    # ---- public API ---------------------------------------------------------------
    def query(self, text: str, tenant: str | None = None) -> dict:
        tenant = tenant or self.settings.default_tenant
        if tenant not in self.registry.tenants():
            raise KeyError(f"unknown tenant {tenant!r}")
        out = self.app.invoke({"query": text, "tenant": tenant, "trace_id": uuid.uuid4().hex[:12], "t0": time.perf_counter(), "stages": {}})
        total = (time.perf_counter() - out["t0"]) * 1000
        return {"trace_id": out["trace_id"], "status": out.get("status", "ok"), "blocked": bool(out.get("blocked")),
                "answer": out.get("answer", ""), "citations": [{"doc_id": m["doc_id"], "edge_id": m["edge_id"]} for m in out.get("stmts", [])],
                "faithfulness": out.get("faithfulness"), "cache_hit": bool(out.get("cache_hit")), "latency_ms": total,
                "hops": out.get("hops"), "route": out.get("route"), "tokens": out.get("tokens", {}), "seeds": out.get("seeds", []),
                "degraded_reasons": out.get("degraded_reasons", []), "abstained": bool(out.get("abstained")), "matched": out.get("matched", []), "error_type": out.get("error_type"), "alerts": [a.kind for a in out.get("alerts", [])]}
