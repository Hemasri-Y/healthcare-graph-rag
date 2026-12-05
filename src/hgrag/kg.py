"""Pipeline steps 4-5: multi-granularity embeddings, property graph, vector index,
hybrid (RRF) entry-point lookup, 1-3 hop traversal, top-K edge pruning."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np

from .config import HyperParams, Settings
from .embed import get_embedder
from .ingest import (Chunk, EntityResolver, Triple, chunk_document, extract_triples, load_corpus)
from .tokenizer import count_tokens


class VectorIndex:
    """Exact cosine index over unit vectors (numpy). The Azure Cosmos DB adapter is
    where DiskANN/HNSW is used; for a corpus of this size exact search is faster and
    gives the ANN recall ceiling."""

    def __init__(self, ids: list[str], vecs: np.ndarray):
        self.ids, self.vecs = ids, vecs

    def search(self, q: np.ndarray, k: int) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        sims = self.vecs @ q
        order = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i])) for i in order]


@dataclass
class Retrieval:
    in_scope: bool
    best_dense: float
    seeds: list[str]
    triples: list[Triple]            # pruned (what the LLM sees)
    unpruned_count: int
    chunks: list[Chunk]
    entry_scores: dict[str, float] = field(default_factory=dict)
    max_hops: int = 2


class KnowledgeGraph:
    def __init__(self, tenant: str, resolver: EntityResolver, settings: Settings):
        self.tenant, self.resolver, self.settings = tenant, resolver, settings
        self.g = nx.MultiDiGraph()
        self.chunks: dict[str, Chunk] = {}
        self.triples: list[Triple] = []
        self.communities: dict[str, str] = {}
        self.entity_idx: VectorIndex | None = None
        self.community_idx: VectorIndex | None = None
        self.chunk_idx: VectorIndex | None = None
        self.raw_texts: dict[str, str] = {}
        self.build_emb_name = None
        self._emb = None   # serving-time embedder (memoised); falls back to the configured one

    # ---- build ---------------------------------------------------------------------
    @classmethod
    def build(cls, docs, resolver: EntityResolver, settings: Settings, tenant: str | None = None) -> "KnowledgeGraph":
        hp = settings.hp
        kg = cls(tenant or settings.default_tenant, resolver, settings)
        for d in docs:
            kg.raw_texts[d.doc_id] = d.text
            n = 0
            for ch in chunk_document(d, resolver, hp.chunk_size, hp.chunk_overlap):
                kg.chunks[ch.chunk_id] = ch
                for t in extract_triples(ch, resolver):
                    t.edge_id = f"e{n}"  # short ids keep citations cheap; (doc_id, edge_id) is unique
                    n += 1
                    kg._add_triple(t)
        kg._embed()
        return kg

    @classmethod
    def from_dir(cls, data_dir, ontology_path, settings: Settings, tenant: str | None = None):
        t = tenant or settings.default_tenant
        return cls.build(load_corpus(data_dir, t), EntityResolver.from_file(ontology_path), settings, t)

    def _add_triple(self, t: Triple):
        self.triples.append(t)
        for n in (t.head, t.tail):
            if n not in self.g:
                self.g.add_node(n, name=self.entity_name(n), chunks=set())
            self.g.nodes[n]["chunks"].add(t.provenance)
        self.g.add_edge(t.head, t.tail, key=t.key, triple=t)

    def entity_name(self, eid: str) -> str:
        e = self.resolver.ontology.get(eid)
        return e["name"] if e else eid.split(":", 1)[-1].replace("_", " ").title()

    def entity_description(self, eid: str) -> str:
        e = self.resolver.ontology.get(eid, {})
        codes = ", ".join(f"{k} {v}" for k, v in e.get("codes", {}).items())
        alias = ", ".join(e.get("aliases", []))
        return f"{self.entity_name(eid)} ({e.get('type', 'Entity')}). Also known as: {alias}. Codes: {codes}".strip()

    def _embed(self):
        emb = get_embedder(self.settings.embedder)
        self.build_emb_name = emb.name
        ents = list(self.g.nodes)
        self.entity_idx = VectorIndex(ents, emb.encode([self.entity_description(e) for e in ents]) if ents else np.zeros((0, 1)))
        # hierarchical community summaries
        und = nx.Graph(self.g)
        comms = nx.algorithms.community.greedy_modularity_communities(und) if und.number_of_edges() else []
        cids, ctexts = [], []
        for i, members in enumerate(comms):
            cid = f"COMM-{i}"
            rels = [f"{self.entity_name(t.head)} {t.relation} {self.entity_name(t.tail)}"
                    for t in self.triples if t.head in members and t.tail in members][:12]
            ctexts.append(f"Community of {', '.join(sorted(self.entity_name(m) for m in members))}. " + "; ".join(rels))
            cids.append(cid)
            for m in members:
                self.communities[m] = cid
        self.community_texts = dict(zip(cids, ctexts))
        self.community_idx = VectorIndex(cids, emb.encode(ctexts) if ctexts else np.zeros((0, 1)))
        cs = list(self.chunks.values())
        self.chunk_idx = VectorIndex([c.chunk_id for c in cs], emb.encode([c.text for c in cs]) if cs else np.zeros((0, 1)))

    # ---- retrieval -------------------------------------------------------------------
    @property
    def emb(self):
        return self._emb or get_embedder(self.settings.embedder)

    def entry_points(self, query: str, n: int = 3) -> tuple[list[str], dict[str, float], bool, float]:
        """Hybrid entry-point lookup: RRF over dense rank, lexical-link rank, degree centrality."""
        rrf_k = self.settings.hp.rrf_k
        qv = self.emb.encode([query])[0]
        ranked = self.entity_idx.search(qv, len(self.entity_idx.ids))
        dense = [e for e, _ in ranked]
        best_dense = ranked[0][1] if ranked else 0.0
        linked = [e for e in self.resolver.find_in_text(query) if e in self.g]
        central = sorted(self.g.nodes, key=lambda x: -self.g.degree(x))
        scores: dict[str, float] = defaultdict(float)
        for ranking, w in ((dense, 1.0), (linked, 1.5), (central, 0.5)):
            for r, e in enumerate(ranking, 1):
                scores[e] += w / (rrf_k + r)
        if linked:
            return linked[:4], dict(scores), True, best_dense
        return sorted(scores, key=scores.get, reverse=True)[:n], dict(scores), False, best_dense

    def traverse(self, seed: str, max_hops: int) -> dict[str, tuple[Triple, int]]:
        """BFS over typed edges (both directions) up to max_hops; returns triple.key -> (triple, hop)."""
        found: dict[str, tuple[Triple, int]] = {}
        frontier, seen = {seed}, {seed}
        for hop in range(1, max_hops + 1):
            nxt = set()
            for n in frontier:
                for u, v, k, d in list(self.g.out_edges(n, keys=True, data=True)) + list(self.g.in_edges(n, keys=True, data=True)):
                    if k not in found:
                        found[k] = (d["triple"], hop)
                    for x in (u, v):
                        if x not in seen:
                            seen.add(x)
                            nxt.add(x)
            frontier = nxt
        return found

    def retrieve(self, query: str, max_hops: int | None = None, top_k: int | None = None,
                 seeds: list[str] | None = None) -> Retrieval:
        hp = self.settings.hp
        max_hops = max_hops or hp.max_hops
        top_k = top_k or hp.top_k_edges
        in_scope, best_dense = True, 1.0
        if seeds is None:
            seeds, scores, linked, best_dense = self.entry_points(query)
            if not linked and best_dense < self.settings.scope_threshold:
                # nothing in the query maps to the graph and nothing is semantically close: abstain
                return Retrieval(False, best_dense, [], [], 0, [], scores, max_hops)
        else:
            seeds = [s for s in seeds if s in self.g]
            scores = {}
        kept: dict[str, Triple] = {}
        unpruned: set[str] = set()
        for s in seeds:
            found = self.traverse(s, max_hops)
            unpruned |= set(found)
            ranked = sorted(found.values(), key=lambda th: (-(th[0].weight / th[1]), th[0].key))
            for t, _ in ranked[:top_k]:
                kept.setdefault(t.key, t)
        triples = sorted(kept.values(), key=lambda t: (-t.weight, t.key))
        cids = list(dict.fromkeys(t.provenance for t in triples))
        return Retrieval(in_scope, best_dense, seeds, triples, len(unpruned), [self.chunks[c] for c in cids if c in self.chunks],
                         scores, max_hops)

    def triple_by_key(self, doc_id: str, edge_id: str) -> Triple:
        if not hasattr(self, "_by_key"):
            self._by_key = {t.key: t for t in self.triples}
        return self._by_key[f"{doc_id}|{edge_id}"]

    def render_triple(self, t: Triple) -> str:
        return (f"{self.entity_name(t.head)} -[{t.relation}]-> {self.entity_name(t.tail)} "
                f"[Source: {t.doc_id} | {t.edge_id}]")

    def context_text(self, triples: list[Triple]) -> str:
        return "\n".join(self.render_triple(t) for t in triples)

    # ---- snapshot (blob/cosmos persistence) ---------------------------------------------
    def snapshot(self) -> dict:
        return {"tenant": self.tenant, "triples": [asdict(t) for t in self.triples],
                "chunks": [asdict(c) for c in self.chunks.values()]}

    def adjacency(self) -> dict[str, list[dict]]:
        adj: dict[str, list[dict]] = defaultdict(list)
        for t in self.triples:
            adj[t.head].append({"rel": t.relation, "to": t.tail, "edge_id": t.edge_id, "w": t.weight})
        return adj

    def stats(self) -> dict:
        return {"tenant": self.tenant, "entities": self.g.number_of_nodes(), "edges": self.g.number_of_edges(),
                "chunks": len(self.chunks), "communities": len(set(self.communities.values())),
                "tokenizer": __import__("hgrag.tokenizer", fromlist=["x"]).get_tokenizer().name,
                "embedder": get_embedder(self.settings.embedder).name}
