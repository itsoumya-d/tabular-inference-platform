import pytest

from app.reliability import (
    CostModel,
    InferenceMetrics,
    ReliableInferenceService,
    RetryExhausted,
    RetryPolicy,
    TransientInferenceError,
    TTLResponseCache,
    call_with_retry,
)


class FakeClock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


class MaxJitter:
    """RNG stub that always picks the top of the jitter range, making delays deterministic."""

    def uniform(self, lo, hi):
        return hi


ROWS = [{"age": 30, "city": "NYC"}, {"age": 40, "city": "LA"}]


def _model(calls, fail_first=0, exc=TransientInferenceError):
    def fn(rows, attempt):
        calls.append(attempt)
        if attempt <= fail_first:
            raise exc("boom")
        return [{"row_index": i, "prediction": float(r["age"])} for i, r in enumerate(rows)]

    return fn


def _service(**kw):
    sleeps = []
    if "cache" not in kw:
        kw["cache"] = TTLResponseCache(ttl_s=60, clock=FakeClock())
    svc = ReliableInferenceService(sleep=sleeps.append, rng=MaxJitter(), **kw)
    return svc, sleeps


# ---- retry ----

def test_backoff_is_exponential_and_capped():
    policy = RetryPolicy(max_attempts=6, base_delay_s=0.1, max_delay_s=0.5)
    assert [policy.backoff_ceiling(n) for n in range(1, 6)] == [0.1, 0.2, 0.4, 0.5, 0.5]


def test_retry_recovers_from_transient_errors_with_jittered_backoff():
    sleeps, calls = [], []
    policy = RetryPolicy(max_attempts=4, base_delay_s=0.1, max_delay_s=1.0)
    result, attempts = call_with_retry(
        lambda a: _model(calls, fail_first=2)(ROWS, a), policy, sleep=sleeps.append, rng=MaxJitter()
    )
    assert attempts == 3 and calls == [1, 2, 3]
    assert sleeps == [0.1, 0.2]
    assert len(result) == 2


def test_jitter_stays_within_backoff_ceiling():
    import random

    sleeps = []
    policy = RetryPolicy(max_attempts=5, base_delay_s=0.1, max_delay_s=0.3)
    with pytest.raises(RetryExhausted):
        call_with_retry(_raise_transient, policy, sleep=sleeps.append, rng=random.Random(7))
    assert len(sleeps) == 4
    for n, delay in enumerate(sleeps, start=1):
        assert 0.0 <= delay <= policy.backoff_ceiling(n)


def _raise_transient(attempt):
    raise TransientInferenceError(f"attempt {attempt}")


def test_retry_exhaustion_reports_attempts_and_last_error():
    sleeps = []
    with pytest.raises(RetryExhausted) as info:
        call_with_retry(_raise_transient, RetryPolicy(max_attempts=3), sleep=sleeps.append, rng=MaxJitter())
    assert info.value.attempts == 3
    assert "attempt 3" in str(info.value.last_error)
    assert len(sleeps) == 2  # no sleep after the final attempt


def test_non_transient_errors_are_not_retried():
    calls = []
    with pytest.raises(ValueError):
        call_with_retry(lambda a: _model(calls, fail_first=5, exc=ValueError)(ROWS, a), RetryPolicy(max_attempts=5))
    assert calls == [1]


def test_invalid_retry_policy_rejected():
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)


# ---- cache ----

def test_cache_key_is_content_hash_independent_of_key_order():
    a = TTLResponseCache.key("ds", [{"x": 1, "y": "a"}], "v1")
    b = TTLResponseCache.key("ds", [{"y": "a", "x": 1}], "v1")
    assert a == b
    assert a != TTLResponseCache.key("ds", [{"x": 2, "y": "a"}], "v1")
    assert a != TTLResponseCache.key("other", [{"x": 1, "y": "a"}], "v1")
    assert a != TTLResponseCache.key("ds", [{"x": 1, "y": "a"}], "v2")  # model rollout invalidates


def test_service_cache_miss_then_hit_skips_model():
    svc, _ = _service()
    calls = []
    first = svc.predict("ds", ROWS, _model(calls))
    second = svc.predict("ds", ROWS, _model(calls))
    assert first["cached"] is False and first["attempts"] == 1
    assert second["cached"] is True and second["attempts"] == 0
    assert second["estimated_cost_usd"] == 0.0
    assert second["predictions"] == first["predictions"]
    assert calls == [1]


def test_cached_predictions_are_isolated_from_caller_mutation():
    svc, _ = _service()
    first = svc.predict("ds", ROWS, _model([]))
    first["predictions"][0]["prediction"] = -999.0
    assert svc.predict("ds", ROWS, _model([]))["predictions"][0]["prediction"] == 30.0


def test_cache_entries_expire_after_ttl():
    clock = FakeClock()
    cache = TTLResponseCache(ttl_s=10, clock=clock)
    cache.put("k", [{"p": 1}], cost_usd=0.1)
    clock.t = 9.99
    assert cache.get("k") is not None
    clock.t = 10.0
    assert cache.get("k") is None
    assert cache.expirations == 1 and len(cache) == 0


def test_service_recomputes_after_expiry():
    clock = FakeClock()
    svc, _ = _service(cache=TTLResponseCache(ttl_s=5, clock=clock))
    calls = []
    svc.predict("ds", ROWS, _model(calls))
    clock.t = 6
    assert svc.predict("ds", ROWS, _model(calls))["cached"] is False
    assert calls == [1, 1]


def test_cache_lru_eviction_at_capacity():
    cache = TTLResponseCache(ttl_s=60, capacity=2, clock=FakeClock())
    cache.put("a", [], 0.0)
    cache.put("b", [], 0.0)
    cache.get("a")  # a becomes most recently used
    cache.put("c", [], 0.0)
    assert cache.get("b") is None
    assert cache.get("a") is not None and cache.get("c") is not None
    assert cache.evictions == 1


# ---- cost + metrics ----

def test_cost_model_bills_every_attempt_plus_compute():
    cm = CostModel(usd_per_1k_rows=1.0, usd_per_compute_second=0.5)
    assert cm.estimate(rows=500, attempts=1, compute_ms=0) == pytest.approx(0.5)
    assert cm.estimate(rows=500, attempts=3, compute_ms=2000) == pytest.approx(1.5 + 1.0)


def test_metrics_math_percentiles_hit_rate_and_cost():
    m = InferenceMetrics()
    for i, latency in enumerate([10, 20, 30, 40, 50, 60, 70, 80, 90, 100]):
        hit = i < 4
        m.record(latency, cache_hit=hit, attempts=0 if hit else 2, cost_usd=0.0 if hit else 0.01,
                 cost_saved_usd=0.01 if hit else 0.0)
    snap = m.snapshot()
    assert snap["requests"] == 10
    assert snap["p50_latency_ms"] == 50.0  # nearest-rank
    assert snap["p95_latency_ms"] == 100.0
    assert snap["cache_hit_rate"] == 0.4
    assert snap["retries"] == 6
    assert snap["estimated_cost_usd"] == pytest.approx(0.06)
    assert snap["avg_cost_per_request_usd"] == pytest.approx(0.006)
    assert snap["estimated_cost_saved_by_cache_usd"] == pytest.approx(0.04)


def test_metrics_empty_and_rolling_window():
    m = InferenceMetrics(window=3)
    assert m.snapshot()["cache_hit_rate"] == 0.0 and m.snapshot()["p95_latency_ms"] == 0.0
    for latency in [1000, 1, 2, 3]:
        m.record(latency, cache_hit=False, attempts=1, cost_usd=0.0)
    snap = m.snapshot()
    assert snap["latency_window"] == 3 and snap["p95_latency_ms"] == 3.0  # old outlier aged out
    assert snap["requests"] == 4


def test_service_records_failure_on_exhaustion():
    svc, sleeps = _service(retry=RetryPolicy(max_attempts=2, base_delay_s=0.05))
    with pytest.raises(RetryExhausted):
        svc.predict("ds", ROWS, _model([], fail_first=99))
    snap = svc.snapshot()
    assert snap["failures"] == 1 and snap["error_rate"] == 1.0 and snap["retries"] == 1
    assert snap["cache_size"] == 0  # failures are never cached
    assert snap["estimated_cost_usd"] > 0  # failed attempts still cost money
    assert sleeps == [0.05]


# ---- API ----

def test_predict_endpoint_cache_and_metrics(client, csv_dataset):
    did = csv_dataset["dataset_id"]
    rows = [{"age": 40, "city": "LA", "score": 20, "joined": "2024-02-01"}]
    first = client.post("/predict", json={"dataset_id": did, "rows": rows}).json()
    second = client.post("/predict", json={"dataset_id": did, "rows": rows}).json()
    assert first["cached"] is False and second["cached"] is True
    assert first["predictions"] == second["predictions"]
    assert first["estimated_cost_usd"] > 0
    metrics = client.get("/metrics/inference").json()
    assert metrics["requests"] == 2 and metrics["cache_hit_rate"] == 0.5
    for key in ("p50_latency_ms", "p95_latency_ms", "estimated_cost_usd", "cache_size"):
        assert key in metrics


def test_predict_endpoint_retries_then_succeeds(client, csv_dataset):
    body = {"dataset_id": csv_dataset["dataset_id"], "rows": [{"age": 31}], "simulate_transient_failures": 2}
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    assert r.json()["attempts"] == 3
    assert client.get("/metrics/inference").json()["retries"] == 2


def test_predict_endpoint_returns_503_when_retries_exhausted(client, csv_dataset):
    body = {"dataset_id": csv_dataset["dataset_id"], "rows": [{"age": 32}], "simulate_transient_failures": 10}
    r = client.post("/predict", json=body)
    assert r.status_code == 503
    assert r.headers["Retry-After"] == "1"
    assert r.json()["detail"] == {"error": "inference_unavailable", "attempts": 3}
    assert client.get("/metrics/inference").json()["failures"] == 1


def test_predict_endpoint_validation(client, csv_dataset):
    assert client.post("/predict", json={"dataset_id": "nope", "rows": [{"a": 1}]}).status_code == 404
    assert client.post("/predict", json={"dataset_id": csv_dataset["dataset_id"], "rows": []}).status_code == 422
