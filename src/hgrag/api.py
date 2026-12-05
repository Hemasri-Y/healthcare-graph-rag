"""FastAPI service. No authentication is implemented (hackathon scope): put it behind Azure
Container Apps ingress auth / API Management before exposing real data."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse, Response
import re

from pydantic import BaseModel, Field, field_validator

from .agents import redteam
from .agents.observability import TelemetryStore
from .agents.sre import SREAgent, SREConfig
from .config import Settings
from .embed import MemoEmbedder, get_embedder
from .graph import Faults, HealthcareGraphRAG
from .store import TenantRegistry

STATIC = Path(__file__).parent / "static"


class QueryIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    tenant_id: str = "hospital-a"

    @field_validator("query")
    @classmethod
    def _clean(cls, v: str) -> str:
        v = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", v).strip()   # drop control chars, keep \n and \t
        if not v:
            raise ValueError("query must contain text")
        return v


class FaultIn(BaseModel):
    stage: str
    kind: str | None = None
    latency_ms: float = 0.0
    per_hop: bool = False
    remaining: int | None = None
    when: str | None = None


def create_engine(settings: Settings | None = None, semantic_guard: bool = True) -> HealthcareGraphRAG:
    s = settings or Settings()
    reg = TenantRegistry(s)
    emb = MemoEmbedder(get_embedder(s.embedder))   # shared by the semantic guard and the cache
    check = redteam.guard
    if semantic_guard and emb.name.startswith("bge"):
        check = redteam.layered_guard(redteam.build_semantic_guard(emb))
    state = Path(s.state_dir)
    tel = TelemetryStore(state / "telemetry.jsonl")
    sre = SREAgent(SREConfig(p95_budget_ms=s.p95_budget_ms))
    eng = HealthcareGraphRAG(reg, s, tel, sre, check=check, faults=Faults(), incident_dir=state / "incidents",
                             use_mcp=os.getenv("HGR_USE_MCP") == "1", emb=emb)
    for t in reg.tenants():          # warm-up: build every tenant graph and load the model before serving
        reg.get(t)
    emb.encode(["warm-up"])
    eng.query("warm-up interaction between warfarin and fluconazole")   # compiles every code path once
    eng.reset_runtime_state()
    return eng


def create_app(engine: HealthcareGraphRAG | None = None) -> FastAPI:
    eng = engine or create_engine()
    app = FastAPI(title="Healthcare Graph RAG", version="0.1.0")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    @app.post("/query")
    def query(body: QueryIn):
        if body.tenant_id not in eng.registry.tenants():
            raise HTTPException(404, "unknown tenant")
        res = eng.query(body.query, body.tenant_id)
        if res["status"] == "error":   # never report an upstream failure as a 200 with an empty answer
            code = 503 if res["error_type"] == "circuit_open" else 502
            raise HTTPException(code, detail={"error": res["error_type"], "trace_id": res["trace_id"],
                                              "message": res["answer"] or "upstream dependency failed"})
        return res

    @app.get("/health")
    def health():
        st = eng.sre.status()
        return {"status": "degraded" if st["circuit"] != "closed" else "ok", "sre": st,
                "tenants": eng.registry.tenants(), "embedder": eng.emb.name}

    @app.get("/metrics")
    def metrics():
        return {"summary": eng.telemetry.summary(), "sre": eng.sre.status(),
                "cache": {"entries": len(eng.cache.entries), "hits": eng.cache.hits, "misses": eng.cache.misses,
                          "hit_ratio": eng.cache.hit_ratio},
                "hyperparameters": eng.settings.hp.as_dict()}

    @app.get("/traces")
    def traces(n: int = Query(30, ge=1, le=500), status: str | None = None):
        return [{k: v for k, v in r.items() if k != "query"} for r in eng.telemetry.recent(n, status=status)]

    @app.get("/graph")
    def graph(tenant_id: str = "hospital-a", limit: int = Query(300, ge=1, le=2000)):
        if tenant_id not in eng.registry.tenants():
            raise HTTPException(404, "unknown tenant")
        kg = eng.registry.get(tenant_id)
        nodes = [{"id": n, "name": kg.entity_name(n), "type": kg.resolver.ontology.get(n, {}).get("type", "Concept")} for n in kg.g.nodes]
        edges = [{"source": t.head, "target": t.tail, "relation": t.relation, "doc_id": t.doc_id, "edge_id": t.edge_id}
                 for t in kg.triples[:limit]]
        return {"tenant": tenant_id, "nodes": nodes, "edges": edges, "stats": kg.stats()}

    @app.get("/dag")
    def dag():
        g = eng.app.get_graph()
        return {"nodes": [n for n in g.nodes], "edges": [{"source": e.source, "target": e.target, "conditional": e.conditional} for e in g.edges]}

    @app.get("/incidents")
    def incidents():
        return eng.telemetry.incidents

    @app.get("/incidents/{name}", response_class=PlainTextResponse)
    def incident(name: str):
        p = eng.incident_dir / name
        if "/" in name or not p.is_file():
            raise HTTPException(404, "not found")
        return p.read_text()

    if os.getenv("HGR_ENABLE_FAULTS") == "1":   # simulated failure injection, for drills only
        @app.post("/admin/faults")
        def add_fault(f: FaultIn):
            eng.faults.add(**f.model_dump())
            return {"rules": len(eng.faults.rules)}

        @app.delete("/admin/faults")
        def clear_faults():
            eng.faults.clear()
            return {"rules": 0}

    return app


def app_factory() -> FastAPI:   # uvicorn hgrag.api:app_factory --factory
    return create_app()
