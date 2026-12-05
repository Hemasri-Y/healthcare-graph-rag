"""Embedders: BAAI/bge-base-en-v1.5 (spec) with a deterministic hashing fallback."""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import numpy as np


class HashEmbedder:
    """Offline, deterministic bag of word + char-trigram hashing. For tests/CI only."""

    name = "hash"
    dim = 384

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            t = t.lower()
            feats = re.findall(r"[a-z0-9]+", t)
            feats += [t[j:j + 3] for j in range(len(t) - 2)]
            for f in feats:
                h = int(hashlib.md5(f.encode()).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0 if h & 1 else -1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


class BGEEmbedder:
    name = "bge-base-en-v1.5"

    def __init__(self):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer("BAAI/bge-base-en-v1.5", local_files_only=True)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )


@lru_cache(maxsize=2)
def get_embedder(kind: str = "auto"):
    if kind == "hash":
        return HashEmbedder()
    try:
        return BGEEmbedder()
    except Exception:
        if kind == "bge":
            raise
        return HashEmbedder()
