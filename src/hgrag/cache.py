"""Semantic + subgraph cache (spec section 5). In-process LRU keyed by query embedding;
a cache hit is served when cosine >= threshold AND the tenant matches. Entries cache the
final retrieval so extraction/traversal/LLM calls are bypassed. A Redis adapter would
store (embedding, payload) per tenant key-prefix; redis is not installed here."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import threading

import numpy as np


@dataclass
class CacheEntry:
    tenant: str
    vec: np.ndarray
    payload: Any
    hops: int


class SemanticCache:
    def __init__(self, threshold: float = 0.94, capacity: int = 1024):
        self.threshold, self.capacity = threshold, capacity
        self.entries: OrderedDict[int, CacheEntry] = OrderedDict()
        self._n = 0
        self.lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, tenant: str, vec: np.ndarray, hops: int) -> tuple[Any, float] | None:
        with self.lock:
            return self._get(tenant, vec, hops)

    def _get(self, tenant, vec, hops):
        best, best_k = -1.0, None
        for k, e in self.entries.items():
            if e.tenant != tenant or e.hops != hops:
                continue
            s = float(e.vec @ vec)
            if s > best:
                best, best_k = s, k
        if best_k is not None and best >= self.threshold:
            self.entries.move_to_end(best_k)
            self.hits += 1
            return self.entries[best_k].payload, best
        self.misses += 1
        return None

    def put(self, tenant: str, vec: np.ndarray, payload: Any, hops: int):
        with self.lock:
            self._n += 1
            self.entries[self._n] = CacheEntry(tenant, vec, payload, hops)
            while len(self.entries) > self.capacity:
                self.entries.popitem(last=False)

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.hits = self.misses = 0

    @property
    def hit_ratio(self) -> float:
        t = self.hits + self.misses
        return self.hits / t if t else 0.0
