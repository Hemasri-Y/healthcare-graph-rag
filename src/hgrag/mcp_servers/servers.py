"""The three MCP servers required by the spec, built on MCP 2.x `MCPServer`.

  mcp-clinical-terminology : ICD-10 / RxNorm / brand-name lookup
  mcp-azure-cosmos-graph   : tenant-scoped subgraph traversal + adjacency point reads
                             (typed traversal API; no free-form Cypher/Gremlin is accepted,
                             which also removes a query-injection surface)
  mcp-telemetry-store      : incident & metric querying
Run one over stdio:  python -m hgrag.mcp_servers.servers terminology|graph|telemetry
"""
from __future__ import annotations

import sys

from mcp.server.mcpserver import MCPServer

from ..agents.observability import TelemetryStore
from ..store import TenantRegistry


def build_terminology_server(registry: TenantRegistry) -> MCPServer:
    srv = MCPServer("mcp-clinical-terminology")
    res = registry.get(registry.tenants()[0]).resolver   # ontology is shared across tenants

    def entry(eid: str) -> dict:
        e = res.ontology[eid]
        return {"id": eid, "name": e["name"], "type": e["type"], "codes": e["codes"], "aliases": e["aliases"]}

    @srv.tool()
    def lookup_term(term: str) -> dict:
        """Resolve a brand name, generic name, alias, RxNorm or ICD-10 code to its canonical entity."""
        eid = res.resolve(term)
        return {"found": True, **entry(eid)} if eid else {"found": False, "term": term}

    @srv.tool()
    def normalize_entities(text: str) -> list[dict]:
        """Find every canonical medical entity mentioned in free text."""
        return [entry(e) for e in res.find_in_text(text)]

    return srv


def build_graph_server(registry: TenantRegistry) -> MCPServer:
    srv = MCPServer("mcp-azure-cosmos-graph")

    @srv.tool()
    def traverse_subgraph(tenant_id: str, seed_entities: list[str], max_hops: int = 2, top_k_edges: int = 15) -> dict:
        """Pruned 1-3 hop typed-edge subgraph around seed entity ids, scoped to one tenant partition."""
        if not 1 <= max_hops <= 3:
            raise ValueError("max_hops must be 1..3")
        kg = registry.get(tenant_id)
        r = kg.retrieve("", max_hops=max_hops, top_k=top_k_edges, seeds=seed_entities)
        return {"seeds": r.seeds, "unpruned_edges": r.unpruned_count,
                "triples": [{"head": t.head, "relation": t.relation, "tail": t.tail, "doc_id": t.doc_id,
                             "edge_id": t.edge_id, "weight": t.weight} for t in r.triples]}

    @srv.tool()
    def read_adjacency(tenant_id: str, entity_id: str) -> list[dict]:
        """Point read of one entity's outgoing typed edges (partition key = tenant_id)."""
        registry.get(tenant_id)
        return registry.cosmos.read_adjacency(tenant_id, entity_id)

    return srv


def build_telemetry_server(telemetry: TelemetryStore) -> MCPServer:
    srv = MCPServer("mcp-telemetry-store")

    @srv.tool()
    def query_metrics(window: int = 200) -> dict:
        """Aggregate latency / cache / token / quality metrics over the last `window` requests."""
        return telemetry.summary(window)

    @srv.tool()
    def query_traces(n: int = 20, status: str | None = None, tenant: str | None = None) -> list[dict]:
        """Most recent structured traces, optionally filtered by status (ok|error|blocked|degraded) or tenant."""
        return [{k: v for k, v in r.items() if k != "query"} for r in telemetry.recent(n, tenant=tenant, status=status)]

    @srv.tool()
    def query_incidents() -> list[dict]:
        """Incidents raised by the SRE agent, with the path of the generated RCA report."""
        return list(telemetry.incidents)

    return srv


if __name__ == "__main__":
    from ..config import Settings

    which = sys.argv[1] if len(sys.argv) > 1 else "graph"
    reg = TenantRegistry(Settings())
    {"terminology": lambda: build_terminology_server(reg), "graph": lambda: build_graph_server(reg),
     "telemetry": lambda: build_telemetry_server(TelemetryStore())}[which]().run()
