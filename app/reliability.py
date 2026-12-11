"""Inference reliability layer for the online serving path.

Wraps a model call with the three things a production endpoint needs on top of
raw inference:

* a content-hash response cache with TTL + LRU bound, so identical requests
  are answered without touching the model;
* bounded retry with exponential backoff and full jitter around the model call,
  retrying only errors marked transient;
* per-request latency and estimated cost accounting, summarised as p50/p95
  latency, cache hit rate, retry counts and cost (including cost avoided by
  the cache).

Clock, sleep and RNG are injectable so every behaviour is testable without
real waiting, network or GPUs.
"""
from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .store import percentile

Predictions = list[dict[str, Any]]


class TransientInferenceError(RuntimeError):
    """A model-call failure worth retrying (timeout, throttling, 5xx upstream)."""


class RetryExhausted(RuntimeError):
    def __init__(self, attempts: int, last_error: BaseException):
        super().__init__(f"inference failed after {attempts} attempts: {last_error}")
        self.attempts = attempts
        self.last_error = last_error


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.01
    max_delay_s: float = 0.2
    retry_on: tuple[type[BaseException], ...] = (TransientInferenceError,)

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay_s < 0 or self.max_delay_s < 0:
            raise ValueError("delays must be non-negative")

    def backoff_ceiling(self, retry_number: int) -> float:
        """Upper bound of the delay before retry N (1-based): base * 2^(N-1), capped."""
        return min(self.max_delay_s, self.base_delay_s * (2 ** (retry_number - 1)))


def call_with_retry(
    fn: Callable[[int], Any],
    policy: RetryPolicy,
    sleep: Callable[[float], None] = time.sleep,
    rng: Optional[random.Random] = None,
) -> tuple[Any, int]:
    """Call ``fn(attempt)`` until it succeeds; return ``(result, attempts)``.

    Errors outside ``policy.retry_on`` propagate immediately. Delays use full
    jitter (uniform in ``[0, ceiling]``) so retrying clients don't synchronise.
    """
    rng = rng if rng is not None else random.Random()
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return fn(attempt), attempt
        except policy.retry_on as exc:
            if attempt == policy.max_attempts:
                raise RetryExhausted(attempt, exc) from exc
            sleep(rng.uniform(0.0, policy.backoff_ceiling(attempt)))
    raise AssertionError("unreachable")  # pragma: no cover


@dataclass
class _CacheEntry:
    predictions: Predictions
    expires_at: float
    cost_usd: float


class TTLResponseCache:
    """Thread-safe LRU cache whose entries also expire after ``ttl_s`` seconds."""

    def __init__(self, ttl_s: float = 300.0, capacity: int = 1024, clock: Callable[[], float] = time.monotonic):
        if ttl_s <= 0 or capacity <= 0:
            raise ValueError("ttl_s and capacity must be positive")
        self.ttl_s = ttl_s
        self.capacity = capacity
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self.expirations = 0
        self.evictions = 0

    @staticmethod
    def key(dataset_id: str, rows: list[dict[str, Any]], model_version: str) -> str:
        """Content hash: same dataset, model version and row values -> same key."""
        payload = json.dumps(
            {"dataset_id": dataset_id, "model_version": model_version, "rows": rows},
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[_CacheEntry]:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if self._clock() >= entry.expires_at:
                del self._entries[key]
                self.expirations += 1
                return None
            self._entries.move_to_end(key)
            return entry

    def put(self, key: str, predictions: Predictions, cost_usd: float) -> None:
        with self._lock:
            self._entries[key] = _CacheEntry(
                predictions=[dict(p) for p in predictions],
                expires_at=self._clock() + self.ttl_s,
                cost_usd=cost_usd,
            )
            self._entries.move_to_end(key)
            while len(self._entries) > self.capacity:
                self._entries.popitem(last=False)
                self.evictions += 1

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.expirations = 0
            self.evictions = 0


@dataclass(frozen=True)
class CostModel:
    """Illustrative serving cost: a per-row model charge billed on every attempt
    (failed attempts still burn compute) plus wall-clock compute time."""

    usd_per_1k_rows: float = 0.002
    usd_per_compute_second: float = 0.0000166667  # ~1 GB-second of serverless compute

    def estimate(self, rows: int, attempts: int, compute_ms: float) -> float:
        per_row = attempts * rows / 1000.0 * self.usd_per_1k_rows
        compute = max(compute_ms, 0.0) / 1000.0 * self.usd_per_compute_second
        return per_row + compute


class InferenceMetrics:
    """Rolling-window request metrics for the online inference path."""

    def __init__(self, window: int = 1000):
        self._lock = threading.Lock()
        self._latencies: deque[float] = deque(maxlen=window)
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._latencies.clear()
            self.requests = 0
            self.cache_hits = 0
            self.failures = 0
            self.retries = 0
            self.cost_usd = 0.0
            self.cost_saved_usd = 0.0

    def record(
        self,
        latency_ms: float,
        *,
        cache_hit: bool,
        attempts: int,
        cost_usd: float,
        cost_saved_usd: float = 0.0,
        failed: bool = False,
    ) -> None:
        with self._lock:
            self.requests += 1
            self._latencies.append(float(latency_ms))
            self.cache_hits += int(cache_hit)
            self.failures += int(failed)
            self.retries += max(attempts - 1, 0)
            self.cost_usd += cost_usd
            self.cost_saved_usd += cost_saved_usd

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            samples = list(self._latencies)
            n = self.requests
            return {
                "requests": n,
                "p50_latency_ms": round(percentile(samples, 50), 3),
                "p95_latency_ms": round(percentile(samples, 95), 3),
                "cache_hits": self.cache_hits,
                "cache_hit_rate": round(self.cache_hits / n, 6) if n else 0.0,
                "retries": self.retries,
                "failures": self.failures,
                "error_rate": round(self.failures / n, 6) if n else 0.0,
                "estimated_cost_usd": round(self.cost_usd, 8),
                "avg_cost_per_request_usd": round(self.cost_usd / n, 8) if n else 0.0,
                "estimated_cost_saved_by_cache_usd": round(self.cost_saved_usd, 8),
                "latency_window": len(samples),
            }


ModelFn = Callable[[list[dict[str, Any]], int], Predictions]


class ReliableInferenceService:
    """Cache -> retrying model call -> metrics, for one model version."""

    def __init__(
        self,
        model_version: str = "synthetic-linear-v1",
        cache: Optional[TTLResponseCache] = None,
        retry: Optional[RetryPolicy] = None,
        cost_model: Optional[CostModel] = None,
        metrics: Optional[InferenceMetrics] = None,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
        rng: Optional[random.Random] = None,
    ):
        self.model_version = model_version
        # Explicit None checks: an empty cache is falsy (len 0), so `cache or ...` would drop it.
        self.cache = cache if cache is not None else TTLResponseCache()
        self.retry = retry if retry is not None else RetryPolicy()
        self.cost_model = cost_model if cost_model is not None else CostModel()
        self.metrics = metrics if metrics is not None else InferenceMetrics()
        self._clock = clock
        self._sleep = sleep
        self._rng = rng if rng is not None else random.Random()

    def predict(self, dataset_id: str, rows: list[dict[str, Any]], model_fn: ModelFn) -> dict[str, Any]:
        """Serve ``rows``; ``model_fn(rows, attempt)`` performs the actual inference.

        Raises ``RetryExhausted`` after the retry budget is spent (recorded as a failure).
        """
        t0 = self._clock()
        key = TTLResponseCache.key(dataset_id, rows, self.model_version)
        cached = self.cache.get(key)
        if cached is not None:
            latency_ms = (self._clock() - t0) * 1000.0
            self.metrics.record(latency_ms, cache_hit=True, attempts=0, cost_usd=0.0, cost_saved_usd=cached.cost_usd)
            return self._response([dict(p) for p in cached.predictions], True, 0, latency_ms, 0.0)

        try:
            predictions, attempts = call_with_retry(
                lambda attempt: model_fn(rows, attempt), self.retry, sleep=self._sleep, rng=self._rng
            )
        except RetryExhausted as exc:
            latency_ms = (self._clock() - t0) * 1000.0
            cost = self.cost_model.estimate(len(rows), exc.attempts, latency_ms)
            self.metrics.record(latency_ms, cache_hit=False, attempts=exc.attempts, cost_usd=cost, failed=True)
            raise

        latency_ms = (self._clock() - t0) * 1000.0
        cost = self.cost_model.estimate(len(rows), attempts, latency_ms)
        self.cache.put(key, predictions, cost)
        self.metrics.record(latency_ms, cache_hit=False, attempts=attempts, cost_usd=cost)
        return self._response(predictions, False, attempts, latency_ms, cost)

    def snapshot(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            **self.metrics.snapshot(),
            "cache_size": len(self.cache),
            "cache_ttl_s": self.cache.ttl_s,
            "cache_expirations": self.cache.expirations,
            "cache_evictions": self.cache.evictions,
            "retry_max_attempts": self.retry.max_attempts,
        }

    def reset(self) -> None:
        self.cache.clear()
        self.metrics.reset()

    def _response(
        self, predictions: Predictions, cached: bool, attempts: int, latency_ms: float, cost: float
    ) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "predictions": predictions,
            "cached": cached,
            "attempts": attempts,
            "latency_ms": round(latency_ms, 3),
            "estimated_cost_usd": round(cost, 8),
        }
