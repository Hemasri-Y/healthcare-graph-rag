import json

import anyio
from mcp.client import Client

from hgrag.agents.observability import TelemetryStore
from hgrag.mcp_servers.servers import build_graph_server, build_telemetry_server, build_terminology_server


def call(server, tool, args):
    async def run():
        async with Client(server) as c:
            r = await c.call_tool(tool, args)
            return r
    return anyio.run(run)


def payload(r):
    if getattr(r, "structured_content", None):
        sc = r.structured_content
        return sc.get("result", sc) if isinstance(sc, dict) else sc
    return json.loads(r.content[0].text)


def test_servers_advertise_expected_tools(registry):
    async def tools(srv):
        async with Client(srv) as c:
            return {t.name for t in (await c.list_tools()).tools}
    assert anyio.run(tools, build_terminology_server(registry)) == {"lookup_term", "normalize_entities"}
    assert anyio.run(tools, build_graph_server(registry)) == {"traverse_subgraph", "read_adjacency"}
    assert anyio.run(tools, build_telemetry_server(TelemetryStore())) == {"query_metrics", "query_traces", "query_incidents"}


def test_terminology_lookup(registry):
    s = build_terminology_server(registry)
    assert payload(call(s, "lookup_term", {"term": "Zocor"}))["id"] == "DRUG:simvastatin"
    assert payload(call(s, "lookup_term", {"term": "N18.3"}))["id"] == "COND:ckd3"
    assert payload(call(s, "lookup_term", {"term": "unobtainium"}))["found"] is False


def test_graph_server_matches_in_process_and_isolates_tenants(registry):
    s = build_graph_server(registry)
    out = payload(call(s, "traverse_subgraph", {"tenant_id": "hospital-a", "seed_entities": ["DRUG:warfarin"], "max_hops": 2}))
    kg = registry.get("hospital-a")
    direct = kg.retrieve("", max_hops=2, seeds=["DRUG:warfarin"])
    assert {(t["doc_id"], t["edge_id"]) for t in out["triples"]} == {(t.doc_id, t.edge_id) for t in direct.triples}
    b = payload(call(s, "traverse_subgraph", {"tenant_id": "hospital-b", "seed_entities": ["DRUG:warfarin"], "max_hops": 2}))
    assert b["triples"] == []
    bad = call(s, "traverse_subgraph", {"tenant_id": "hospital-a", "seed_entities": ["DRUG:warfarin"], "max_hops": 9})
    assert bad.is_error                      # MCP reports tool failures as error results, not exceptions


def test_telemetry_server(registry):
    t = TelemetryStore()
    t.emit({"trace_id": "a", "status": "ok", "total_ms": 10.0, "tenant": "hospital-a", "query": "x"})
    t.add_incident({"kind": "LATENCY_P95"})
    s = build_telemetry_server(t)
    assert payload(call(s, "query_metrics", {}))["n"] == 1
    traces = payload(call(s, "query_traces", {"n": 5}))
    assert traces[0]["trace_id"] == "a" and "query" not in traces[0]
    assert payload(call(s, "query_incidents", {}))[0]["kind"] == "LATENCY_P95"
