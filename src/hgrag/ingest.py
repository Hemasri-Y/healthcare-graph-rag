"""Pipeline steps 1-3: load documents, entity-aware chunking, canonical resolution,
triple extraction."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .tokenizer import get_tokenizer

# --- relation lexicon: surface phrase -> typed edge ---------------------------------
RELATIONS: list[tuple[str, str]] = [
    ("increases bleeding risk with", "INTERACTS_WITH"),
    ("increases risk of", "INCREASES_RISK_OF"),
    ("is metabolized by", "METABOLIZED_BY"),
    ("is contraindicated in", "CONTRAINDICATED_IN"),
    ("requires dose adjustment in", "REQUIRES_DOSE_ADJUSTMENT_IN"),
    ("requires prior authorization for", "REQUIRES_PRIOR_AUTH_FOR"),
    ("requires documentation of", "REQUIRES_DIAGNOSIS"),
    ("requires step therapy with", "REQUIRES_STEP_THERAPY_WITH"),
    ("requires de-identification of", "REQUIRES_DEIDENTIFICATION_OF"),
    ("requires audit logging of", "REQUIRES_AUDIT_OF"),
    ("requires patient consent for", "REQUIRES_CONSENT_FOR"),
    ("requires partitioning by", "REQUIRES_PARTITION_BY"),
    ("is indicated for", "INDICATED_FOR"),
    ("is coded as", "CODED_AS"),
    ("inhibits", "INHIBITS"),
]
_REL_RE = re.compile(
    r"^(?P<head>.+?)\s+(?P<rel>" + "|".join(re.escape(p) for p, _ in RELATIONS) + r")\s+(?P<tail>.+?)\.?$",
    re.I,
)
_REL_MAP = {p: r for p, r in RELATIONS}
_PAREN = re.compile(r"\s*\((?:ICD-10\s+)?[^)]*\)")
_TRAIL = re.compile(r"\s+(when|if|while)\b.*$", re.I)

# relation weights used for subgraph pruning (clinical-risk edges outrank administrative ones)
EDGE_WEIGHT = {
    "INCREASES_RISK_OF": 1.0, "CONTRAINDICATED_IN": 1.0, "INTERACTS_WITH": 1.0,
    "INHIBITS": 0.9, "METABOLIZED_BY": 0.9, "REQUIRES_DOSE_ADJUSTMENT_IN": 0.9,
    "REQUIRES_PRIOR_AUTH_FOR": 0.8, "REQUIRES_DIAGNOSIS": 0.8, "REQUIRES_STEP_THERAPY_WITH": 0.8,
    "INDICATED_FOR": 0.7, "CODED_AS": 0.7,
}


@dataclass
class Document:
    doc_id: str
    text: str
    tenant: str = "hospital-a"
    sections: list[tuple[str, str]] = field(default_factory=list)  # (header, body)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    section: str
    text: str
    n_tokens: int
    entity_ids: list[str] = field(default_factory=list)  # bi-directional pointer chunk -> entities


@dataclass
class Triple:
    head: str
    relation: str
    tail: str
    provenance: str   # chunk id
    doc_id: str
    edge_id: str
    weight: float = 0.5

    @property
    def key(self) -> str:
        """Globally unique within a tenant; edge_id alone is only unique within a document."""
        return f"{self.doc_id}|{self.edge_id}"


# --- step 1: loaders -----------------------------------------------------------------
def _split_md(text: str) -> list[tuple[str, str]]:
    sections, header, buf = [], "Preamble", []
    for line in text.splitlines():
        if line.startswith("## "):
            if buf:
                sections.append((header, "\n".join(buf).strip()))
            header, buf = line[3:].strip(), []
        elif line.startswith("# "):
            continue
        else:
            buf.append(line)
    if buf:
        sections.append((header, "\n".join(buf).strip()))
    return [(h, b) for h, b in sections if b]


def load_document(path: Path, tenant: str = "hospital-a") -> Document:
    suffix = path.suffix.lower()
    doc_id = path.stem
    if suffix == ".json":  # FHIR-style
        obj = json.loads(path.read_text())
        doc_id = obj.get("id", doc_id)
        body = "\n".join(obj.get("statements", []))
        sections = [(obj.get("section", "FHIR"), body)]
    elif suffix == ".pdf":
        from pypdf import PdfReader

        text = "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
        sections = _split_md(text) or [("Document", text)]
    elif suffix == ".docx":
        import docx

        text = "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
        sections = _split_md(text) or [("Document", text)]
    else:
        sections = _split_md(path.read_text())
    return Document(doc_id, "\n".join(b for _, b in sections), tenant, sections)


def load_corpus(data_dir: str | Path, tenant: str = "hospital-a") -> list[Document]:
    exts = {".md", ".txt", ".json", ".pdf", ".docx"}
    return [load_document(p, tenant) for p in sorted(Path(data_dir).iterdir()) if p.suffix.lower() in exts]


# --- step 3: canonical entity resolution ----------------------------------------------
class EntityResolver:
    def __init__(self, ontology: dict):
        self.ontology = ontology
        self.lookup: dict[str, str] = {}
        for eid, e in ontology.items():
            for k in [e["name"], *e.get("aliases", []), *e.get("codes", {}).values()]:
                self.lookup[k.lower()] = eid

    @classmethod
    def from_file(cls, path: str | Path) -> "EntityResolver":
        return cls(json.loads(Path(path).read_text()))

    def resolve(self, mention: str) -> str | None:
        m = _TRAIL.sub("", _PAREN.sub("", mention)).strip().strip(".").lower()
        return self.lookup.get(m) or self.lookup.get(re.sub(r"^policy\s+", "", m))

    def find_in_text(self, text: str) -> list[str]:
        """All canonical entities mentioned (longest alias first, word-boundary)."""
        low, found = text.lower(), []
        for k in sorted(self.lookup, key=len, reverse=True):
            if re.search(r"(?<![\w-])" + re.escape(k) + r"(?![\w-])", low):
                eid = self.lookup[k]
                if eid not in found:
                    found.append(eid)
        return found


# --- step 2: entity-aware chunking ------------------------------------------------------
def chunk_document(doc: Document, resolver: EntityResolver, size: int = 500, overlap: int = 50) -> list[Chunk]:
    """Section-aware windows of `size` tokens with `overlap`. Windows are snapped to line
    boundaries so a statement (e.g. dosage + contraindication) is never cut mid-sentence;
    the section header is preserved on every chunk."""
    tk = get_tokenizer()
    chunks: list[Chunk] = []
    for si, (header, body) in enumerate(doc.sections):
        lines = [l for l in body.splitlines() if l.strip()]
        counts = [tk.count(l) for l in lines]
        i = 0
        while i < len(lines):
            j, total = i, 0
            while j < len(lines) and (total + counts[j] <= size or j == i):
                total += counts[j]
                j += 1
            text = "\n".join(lines[i:j])
            cid = f"{doc.doc_id}#s{si}c{len(chunks)}"
            chunks.append(Chunk(cid, doc.doc_id, header, f"[{header}]\n{text}", total, resolver.find_in_text(text)))
            if j >= len(lines):
                break
            # step back to create ~overlap tokens of overlap (whole lines only)
            back, k = 0, j
            while k > i + 1 and back + counts[k - 1] <= overlap:
                k -= 1
                back += counts[k]
            i = k if k > i else j
    return chunks


# --- step 1: triple extraction (rule-based; temperature is N/A) -------------------------
def extract_triples(chunk: Chunk, resolver: EntityResolver) -> list[Triple]:
    out: list[Triple] = []
    for line in chunk.text.splitlines()[1:]:
        m = _REL_RE.match(line.strip())
        if not m:
            continue
        rel = _REL_MAP[m.group("rel").lower()]
        head = resolver.resolve(m.group("head")) or _slug(m.group("head"))
        tail = resolver.resolve(m.group("tail")) or _slug(m.group("tail"))
        eid = f"E-{chunk.doc_id}-{len(out)}-{chunk.chunk_id.split('#')[1]}"
        out.append(Triple(head, rel, tail, chunk.chunk_id, chunk.doc_id, eid, EDGE_WEIGHT.get(rel, 0.5)))
    return out


def _slug(s: str) -> str:
    return "X:" + re.sub(r"\W+", "_", _PAREN.sub("", s).strip().lower()).strip("_")
