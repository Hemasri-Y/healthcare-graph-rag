"""HIPAA/DISHA PHI redaction (regex identifiers). Covers a subset of the 18 HIPAA
identifiers; free-text names are only caught after a title/'patient' cue, which is a
known limitation (no NER model)."""
from __future__ import annotations

import re

_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("SSN", re.compile(r"\b\d{3}[- ]\d{2}[- ]\d{4}\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?\d{1,2}[ .-])?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}(?!\d)")),
    ("MRN", re.compile(r"\b(?:MRN|medical record (?:number|no\.?)|member id|policy id|insurance id)\s*[:#]?\s*[A-Z0-9-]{5,}\b", re.I)),
    ("DOB", re.compile(r"\b(?:DOB|date of birth|born(?: on)?)\s*[:\-]?\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", re.I)),
    ("DATE", re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b")),
    ("ADDRESS", re.compile(r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s+){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Blvd)\b\.?")),
    ("NAME", re.compile(r"\b(?i:patient|mr|mrs|ms|dr)\.?\s+(?:[A-Z][a-z]+)(?:\s+[A-Z][a-z]+)?\b")),
    ("ID", re.compile(r"\b(?:aadhaar|aadhar)\s*[:#]?\s*\d{4}\s?\d{4}\s?\d{4}\b", re.I)),
]


def redact(text: str) -> tuple[str, list[dict]]:
    """Return (redacted_text, findings). Findings never contain the matched value."""
    findings: list[dict] = []
    out = text
    for label, pat in _PATTERNS:
        def sub(m, label=label):
            findings.append({"type": label})
            return f"[REDACTED:{label}]"
        out = pat.sub(sub, out)
    return out, findings


def contains_phi(text: str) -> bool:
    return bool(redact(text)[1])
