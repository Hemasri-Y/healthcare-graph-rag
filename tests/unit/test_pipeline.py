from hgrag.config import HyperParams, Settings
from hgrag.ingest import Document, EntityResolver, chunk_document
from hgrag.kg import KnowledgeGraph
from hgrag.tools import (bind_registry, citation_verifier, multi_hop_subgraph_retriever,
                         phi_redaction_scrubber)
import pytest

RES = EntityResolver.from_file("data/ontology.json")


def test_resolver_brand_generic_and_codes():
    assert RES.resolve("Zocor") == "DRUG:simvastatin"
    assert RES.resolve("Simvastatin (Zocor)") == "DRUG:simvastatin"
    assert RES.resolve("I48.91") == "COND:afib"
    assert set(RES.find_in_text("patient with N18.3 on Lipitor")) == {"COND:ckd3", "DRUG:atorvastatin"}


def test_chunking_size_overlap_and_header():
    lines = [f"Metformin is indicated for Type 2 Diabetes Mellitus variant {i}." for i in range(30)]
    doc = Document("D", "\n".join(lines), sections=[("Dosing", "\n".join(lines))])
    chunks = chunk_document(doc, RES, size=60, overlap=15)
    assert len(chunks) > 1
    assert all(c.text.startswith("[Dosing]") for c in chunks)
    assert all(c.n_tokens <= 60 for c in chunks)
    # overlap: consecutive chunks share at least one whole line
    a, b = chunks[0].text.splitlines(), chunks[1].text.splitlines()
    assert set(a[1:]) & set(b[1:])
    # no statement is cut mid-line
    covered = {l for c in chunks for l in c.text.splitlines()[1:]}
    assert covered == set(lines)


def test_corpus_has_no_unresolved_entities(kg):
    assert not [t for t in kg.triples if t.head.startswith("X:") or t.tail.startswith("X:")]


def test_two_hop_path_surfaces(kg):
    r = kg.retrieve("interaction between clarithromycin and simvastatin", max_hops=2)
    rels = {(t.head, t.relation, t.tail) for t in r.triples}
    assert ("DRUG:clarithromycin", "INHIBITS", "ENZYME:cyp3a4") in rels
    assert ("DRUG:simvastatin", "METABOLIZED_BY", "ENZYME:cyp3a4") in rels


def test_hop_radius_limits_reach(kg):
    one = kg.retrieve("", max_hops=1, seeds=["DRUG:clarithromycin"])
    two = kg.retrieve("", max_hops=2, seeds=["DRUG:clarithromycin"])
    assert one.unpruned_count < two.unpruned_count


def test_top_k_pruning_cap(kg):
    r = kg.retrieve("", max_hops=3, top_k=3, seeds=["DRUG:apixaban"])
    assert len(r.triples) <= 3 and r.unpruned_count > 3


def test_tenant_isolation(registry):
    a, b = registry.get("hospital-a"), registry.get("hospital-b")
    assert {t.doc_id for t in b.triples} == {"B-001"}
    assert not {(t.doc_id, t.edge_id) for t in a.triples} & {(t.doc_id, t.edge_id) for t in b.triples}
    assert len({(t.doc_id, t.edge_id) for t in a.triples}) == len(a.triples)
    assert registry.cosmos.read_adjacency("hospital-b", "POLICY:pa-101") == []
    with pytest.raises(KeyError):
        registry.get("hospital-z")
    with pytest.raises(ValueError):
        registry.blob.get("../etc", "passwd")


def test_hyperparam_validation():
    with pytest.raises(ValueError):
        HyperParams(max_hops=4).validate()
    with pytest.raises(ValueError):
        HyperParams(chunk_overlap=500).validate()


def test_tools(registry):
    bind_registry(registry)
    out = phi_redaction_scrubber.invoke({"text": "Patient John Smith SSN 123-45-6789"})
    assert "123-45-6789" not in out["redacted"] and "John" not in out["redacted"]
    r = multi_hop_subgraph_retriever.invoke({"seed_entities": ["DRUG:warfarin"], "max_hops": 2, "tenant_id": "hospital-a"})
    assert any("Fluconazole" in t for t in r["triples"])
    ctx = "Clarithromycin -[INHIBITS]-> CYP3A4 [Source: DDI-001 | E-1]"
    ok = citation_verifier.invoke({"claim": "Clarithromycin inhibits CYP3A4. [Source: DDI-001 | E-1]", "subgraph_context": ctx})
    bad = citation_verifier.invoke({"claim": "Clarithromycin induces CYP3A4. [Source: DDI-001 | E-1]", "subgraph_context": ctx})
    assert ok["supported"] and not bad["supported"]
