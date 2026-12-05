"""The six configurable hyper-parameters (spec section 4) plus runtime settings."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field


@dataclass
class HyperParams:
    chunk_size: int = 500            # 1. semantic chunk size (tokens)
    chunk_overlap: int = 50          # 1. overlap (tokens)
    max_hops: int = 2                # 2. traversal radius, range 1-3 (SRE may throttle to 1)
    top_k_edges: int = 15            # 3. kept triples per seed entity
    rrf_k: int = 60                  # 4. reciprocal-rank-fusion smoothing constant
    synthesis_temperature: float = 0.0   # 5. clinical synthesis
    extraction_temperature: float = 0.1  # 5. triple extraction (used by LLM extractors only)
    cache_threshold: float = 0.94    # 6. semantic cache cosine threshold

    def validate(self) -> "HyperParams":
        if not 1 <= self.max_hops <= 3:
            raise ValueError("max_hops must be in 1..3")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be < chunk_size")
        if self.top_k_edges < 1:
            raise ValueError("top_k_edges must be >= 1")
        if not 0.0 < self.cache_threshold <= 1.0:
            raise ValueError("cache_threshold must be in (0, 1]")
        return self

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Settings:
    hp: HyperParams = field(default_factory=HyperParams)
    embedder: str = os.getenv("HGR_EMBEDDER", "auto")   # auto | bge | hash
    data_dir: str = os.getenv("HGR_DATA_DIR", "data/corpus")
    state_dir: str = os.getenv("HGR_STATE_DIR", "var")
    default_tenant: str = os.getenv("HGR_TENANT", "hospital-a")
    scope_threshold: float = float(os.getenv("HGR_SCOPE_THRESHOLD", "0.62"))  # abstain below this dense similarity if no entity is linked
    p95_budget_ms: float = 2500.0
    cache_hit_budget_ms: float = 400.0
