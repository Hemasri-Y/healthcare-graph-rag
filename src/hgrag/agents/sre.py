"""SRE agent: continuous health check + circuit breaker.

Policy (all thresholds configurable):
  * P95 over the rolling window > budget          -> cap max_hops at 1            (LATENCY_P95)
  * >= N HTTP 429 from the primary LLM in window  -> route to fallback model      (RATE_LIMIT)
  * >= N Cosmos RU/s throttles in window          -> cap max_hops at 1            (RU_THROTTLE)
  * K consecutive failures                        -> open breaker, fail fast      (CIRCUIT_OPEN)
  * after cooldown one probe is allowed (half-open); success closes the breaker.
Alerts fire on state transitions only, so RCA is not triggered once per request."""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from .observability import percentile


@dataclass
class SREConfig:
    p95_budget_ms: float = 2500.0
    window: int = 50
    min_samples: int = 10
    rate_limit_threshold: int = 3
    ru_throttle_threshold: int = 3
    breaker_failures: int = 5
    breaker_cooldown_s: float = 10.0
    throttled_hops: int = 1
    hop_cap_ttl_s: float = 30.0   # a cap expires on its own: SRE only sees traffic, so without this it could stay on while idle


@dataclass
class Plan:
    allow: bool
    max_hops_cap: int | None   # None = no cap
    route: str                 # primary | fallback
    reason: str = ""


@dataclass
class Alert:
    kind: str
    severity: str
    detail: str
    ts: float = field(default_factory=time.time)


class SREAgent:
    def __init__(self, cfg: SREConfig | None = None, clock: Callable[[], float] = time.time):
        self.cfg, self.clock = cfg or SREConfig(), clock
        self.lat: deque[float] = deque(maxlen=self.cfg.window)
        self.errs: deque[str | None] = deque(maxlen=self.cfg.window)
        self.circuit = "closed"
        self.opened_at = 0.0
        self.consecutive = 0
        self.hop_cap_reason: str | None = None
        self.cap_set_at = 0.0
        self.route = "primary"
        self.alerts: list[Alert] = []
        self._probe_inflight = False
        self.lock = threading.Lock()

    def reset(self):
        self.__init__(self.cfg, self.clock)

    def _expire_cap_locked(self):
        if self.hop_cap_reason and self.clock() - self.cap_set_at >= self.cfg.hop_cap_ttl_s:
            self.hop_cap_reason = None
            self.lat.clear()   # stale slow samples would re-trigger the cap on the very next request
            self.errs = deque((e for e in self.errs if e != "cosmos_throttle"), maxlen=self.cfg.window)
            self.alerts.append(Alert("HOPS_RESTORED", "info", f"hop cap expired after {self.cfg.hop_cap_ttl_s:.0f}s"))

    # -- before the request: what am I allowed to do? ----------------------------------------
    def plan(self) -> Plan:
        with self.lock:
            self._expire_cap_locked()
            if self.circuit == "open":
                if self.clock() - self.opened_at >= self.cfg.breaker_cooldown_s:
                    self.circuit, self._probe_inflight = "half_open", False
                else:
                    return Plan(False, self.cfg.throttled_hops, self.route, "circuit open")
            if self.circuit == "half_open":
                if self._probe_inflight:
                    return Plan(False, self.cfg.throttled_hops, self.route, "circuit half-open, probe in flight")
                self._probe_inflight = True
            cap = self.cfg.throttled_hops if self.hop_cap_reason else None
            return Plan(True, cap, self.route, self.hop_cap_reason or "")

    # -- after the request ------------------------------------------------------------------
    def observe(self, record: dict) -> list[Alert]:
        new: list[Alert] = []
        c = self.cfg
        with self.lock:
            status, err = record.get("status"), record.get("error_type")
            if status in ("ok", "degraded", "error"):
                self.lat.append(record.get("total_ms", 0.0))
            if status != "blocked":
                self.errs.append(err if status == "error" else None)
            failed = status == "error"
            self.consecutive = self.consecutive + 1 if failed else (0 if status != "blocked" else self.consecutive)

            # breaker transitions
            if self.circuit == "half_open":
                if failed:
                    self._open(new, "probe failed")
                elif status in ("ok", "degraded"):
                    self.circuit, self.consecutive = "closed", 0
                    new.append(Alert("CIRCUIT_CLOSED", "info", "probe succeeded; breaker closed"))
            elif self.circuit == "closed" and self.consecutive >= c.breaker_failures:
                self._open(new, f"{self.consecutive} consecutive failures (last: {err})")

            # rolling-window policies
            n429 = sum(e == "http_429" for e in self.errs)
            nru = sum(e == "cosmos_throttle" for e in self.errs)
            p95 = percentile(list(self.lat), 0.95)
            if n429 >= c.rate_limit_threshold and self.route != "fallback":
                self.route = "fallback"
                new.append(Alert("RATE_LIMIT", "warning", f"{n429} HTTP 429 in last {len(self.errs)} requests; routing to fallback model"))
            elif n429 == 0 and self.route == "fallback":
                self.route = "primary"
                new.append(Alert("RATE_LIMIT_CLEARED", "info", "429s rolled out of window; primary route restored"))
            reason = None
            if nru >= c.ru_throttle_threshold:
                reason = "RU_THROTTLE"
            elif len(self.lat) >= c.min_samples and p95 > c.p95_budget_ms:
                reason = "LATENCY_P95"
            if reason and not self.hop_cap_reason:
                self.hop_cap_reason = reason
                self.cap_set_at = self.clock()
                new.append(Alert(reason, "warning", f"p95={p95:.0f}ms (budget {c.p95_budget_ms:.0f}), RU throttles={nru}; max_hops capped at {c.throttled_hops}"))
            elif not reason and self.hop_cap_reason and (len(self.lat) < c.min_samples or p95 < 0.8 * c.p95_budget_ms):
                self.hop_cap_reason = None
                new.append(Alert("HOPS_RESTORED", "info", f"p95={p95:.0f}ms; max_hops cap removed"))
            self.alerts.extend(new)
        return new

    def _open(self, new: list[Alert], why: str):
        self.circuit, self.opened_at = "open", self.clock()
        new.append(Alert("CIRCUIT_OPEN", "critical", why))

    def status(self) -> dict:
        with self.lock:
            self._expire_cap_locked()
            return {"circuit": self.circuit, "route": self.route, "hop_cap": self.cfg.throttled_hops if self.hop_cap_reason else None,
                    "hop_cap_reason": self.hop_cap_reason, "p95_ms": percentile(list(self.lat), 0.95),
                    "window": len(self.lat), "consecutive_failures": self.consecutive}
