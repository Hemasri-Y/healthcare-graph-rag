"""LangChain typed tools bound to the reasoning node (spec section 5)."""
from __future__ import annotations

import re

from langchain_core.tools import tool

from .ingest import RELATIONS
from .phi import redact
from .store import TenantRegistry

_REGISTRY: TenantRegistry | None = None
_SURFACE = {rel: phrase for phrase, rel in reversed(RELATIONS)}  # rel -> surface phrase
_CITE = re.compile(r"\[Source:\s*([^|\]]+?)\s*\|\s*([^\]]+?)\s*\]")
_LINE = re.compile(r"^(?P<h>.+?) -\[(?P<r>\w+)\]-> (?P<t>.+?) \[Source: (?P<d>[^|]+?) \| (?P<e>[^\]]+)\]$")


def bind_registry(reg: TenantRegistry):
    global _REGISTRY
    _REGISTRY = reg


def _registry() -> TenantRegistry:
    if _REGISTRY is None:
        raise RuntimeError("bind_registry() has not been called")
    return _REGISTRY


def surface(relation: str) -> str:
    return _SURFACE.get(relation, relation.lower().replace("_", " "))


@tool
def phi_redaction_scrubber(text: str) -> dict:
    """Redact HIPAA/DISHA identifiers (SSN, MRN, phone, e-mail, DOB, address, names after a cue)."""
    red, findings = redact(text)
    return {"redacted": red, "findings": findings}


@tool
def multi_hop_subgraph_retriever(seed_entities: list[str], max_hops: int = 2, tenant_id: str = "hospital-a") -> dict:
    """Retrieve the pruned 1-3 hop typed-edge subgraph around canonical seed entity ids for one tenant."""
    if not 1 <= max_hops <= 3:
        raise ValueError("max_hops must be 1..3")
    kg = _registry().get(tenant_id)
    r = kg.retrieve("", max_hops=max_hops, seeds=list(seed_entities))
    return {"seeds": r.seeds, "unpruned_edges": r.unpruned_count,
            "triples": [kg.render_triple(t) for t in r.triples], "max_hops": max_hops}


@tool
def citation_verifier(claim: str, subgraph_context: str) -> dict:
    """Verify one claim: it must carry a [Source: Doc | Edge] citation that exists in the
    context AND the claim text must state that edge's head, relation and tail."""
    cites = _CITE.findall(claim)
    if not cites:
        return {"supported": False, "reason": "no citation"}
    body = _CITE.sub("", claim).lower()
    lines = {}
    for ln in subgraph_context.splitlines():
        m = _LINE.match(ln.strip())
        if m:
            lines[(m["d"].strip(), m["e"].strip())] = m
    for doc, edge in cites:
        m = lines.get((doc.strip(), edge.strip()))
        if m is None:
            return {"supported": False, "reason": f"citation {doc}|{edge} not in context"}
        need = [m["h"].lower(), m["t"].lower(), surface(m["r"])]
        missing = [n for n in need if n not in body]
        if missing:
            return {"supported": False, "reason": f"claim does not state {missing} of cited edge"}
    return {"supported": True, "reason": "ok"}
