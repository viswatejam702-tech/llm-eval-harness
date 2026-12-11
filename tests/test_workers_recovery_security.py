"""
Failure-Injection, Worker Crash Recovery, Concurrency, and Security Tests
for Aegis Research Lab.
"""

from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from pathlib import Path
from typing import List, Optional

import pytest
from fastapi.testclient import TestClient

from aegis_lab.adapters.runtime import AdapterResponse, CircuitBreaker, ModelAdapter, RetryPolicy
from aegis_lab.security import (
    SlidingWindowRateLimiter,
    sandbox_run_python,
    validate_hf_model_id,
    validate_safe_path,
)
from aegis_lab.storage.database import DatabaseManager
from aegis_lab.storage.models import EvalDatasetRecord, EvalRunRecord, ExperimentRecord, utcnow
from aegis_lab.storage.parquet_store import ParquetAnalyticsStore
from aegis_lab.workers.runner import execute_eval_run, recover_orphaned_runs
from serving.server import create_research_app


class FailingAdapter(ModelAdapter):
    adapter_type = "always_fail"

    def __init__(self, fail_count: int = 999) -> None:
        super().__init__(
            "org/failing-model",
            retry_policy=RetryPolicy(max_retries=1, base_delay_s=0.01, max_delay_s=0.02, timeout_s=2.0),
            circuit_breaker=CircuitBreaker(failure_threshold=2, recovery_timeout_s=60.0),
        )
        self.remaining_failures = fail_count
        self.attempts = 0

    async def _generate_once(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 64,
        seed: int = 42,
    ) -> AdapterResponse:
        self.attempts += 1
        if self.remaining_failures > 0:
            self.remaining_failures -= 1
            raise RuntimeError("Injected upstream inference fault")
        return AdapterResponse(text="Recovered response", model_id=self.model_id, adapter_type=self.adapter_type, latency_ms=2.0)


class ConcurrencyProbeAdapter(ModelAdapter):
    adapter_type = "concurrency_probe"

    def __init__(self) -> None:
        super().__init__("org/concurrency-probe")
        self.in_flight = 0
        self.max_in_flight = 0

    async def _generate_once(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 32,
        seed: int = 42,
    ) -> AdapterResponse:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(0.03)
        self.in_flight -= 1
        return AdapterResponse(text="ok", model_id=self.model_id, adapter_type=self.adapter_type, latency_ms=30.0)


def test_failure_injection_circuit_breaker_and_explicit_item_failures(tmp_path: Path):
    db_mgr = DatabaseManager(f"sqlite:///{tmp_path / 'fail.db'}")
    db_mgr.init_schema()
    store = ParquetAnalyticsStore(tmp_path / "artifacts")

    cases_path = tmp_path / "cases.json"
    cases = [
        {"id": f"c_{i}", "dimension": "factuality", "cohort": "core", "prompt": f"q {i}", "expected": {"required_terms": ["ok"]}}
        for i in range(4)
    ]
    cases_path.write_text(json.dumps(cases), encoding="utf-8")

    with db_mgr.session_scope() as db:
        ds = EvalDatasetRecord(
            tenant_id="default",
            name="tiny",
            version="1.0",
            item_count=4,
            content_sha256="abc",
            artifact_path=str(cases_path),
        )
        db.add(ds)
        db.flush()
        exp = ExperimentRecord(
            tenant_id="default",
            name="fail_exp",
            model_id="org/failing-model",
            adapter_type="always_fail",
            dataset_id=ds.id,
            dataset_version="1.0",
        )
        db.add(exp)
        db.flush()
        run = EvalRunRecord(tenant_id="default", experiment_id=exp.id, status="QUEUED", dimensions=["factuality"], seeds=[42])
        db.add(run)
        db.flush()
        run_id = run.id

    adapter = FailingAdapter(fail_count=999)
    res = asyncio.run(execute_eval_run(db_mgr, store, run_id=run_id, adapter_override=adapter, concurrency=1))
    assert res["status"] == "FAILED"
    assert res["summary"]["pass_rate"] == 0.0
    assert adapter.breaker.state == "open"
    items = store.query_run_items(res["parquet_path"])
    assert len(items) == 4
    assert all(not it["passed"] and it["failure_reason"] for it in items)


def test_worker_crash_recovery_requeues_then_fails(tmp_path: Path):
    db_mgr = DatabaseManager(f"sqlite:///{tmp_path / 'recover.db'}")
    db_mgr.init_schema()

    with db_mgr.session_scope() as db:
        ds = EvalDatasetRecord(tenant_id="default", name="d", version="1", item_count=1, content_sha256="h", artifact_path="x")
        db.add(ds)
        db.flush()
        exp = ExperimentRecord(tenant_id="default", name="e", model_id="m", dataset_id=ds.id, dataset_version="1")
        db.add(exp)
        db.flush()

        # Orphan 1: attempt 1 -> should re-queue
        r1 = EvalRunRecord(
            tenant_id="default",
            experiment_id=exp.id,
            status="RUNNING",
            attempt_count=1,
            worker_id="dead_worker_1",
            lease_expires_at=utcnow() - timedelta(minutes=5),
        )
        # Orphan 2: attempt 3 -> should transition explicitly to FAILED
        r2 = EvalRunRecord(
            tenant_id="default",
            experiment_id=exp.id,
            status="RUNNING",
            attempt_count=3,
            worker_id="dead_worker_2",
            lease_expires_at=utcnow() - timedelta(minutes=5),
        )
        db.add_all([r1, r2])
        db.flush()
        r1_id, r2_id = r1.id, r2.id

    with db_mgr.session_scope() as db:
        count = recover_orphaned_runs(db)
        assert count == 2
        assert db.get(EvalRunRecord, r1_id).status == "QUEUED"
        assert db.get(EvalRunRecord, r2_id).status == "FAILED"


def test_bounded_batch_concurrency():
    probe = ConcurrencyProbeAdapter()
    prompts: List[str] = [f"prompt {i}" for i in range(10)]
    res = asyncio.run(probe.generate_batch(prompts, concurrency=3, seed=7))
    assert len(res) == 10
    assert 1 <= probe.max_in_flight <= 3


def test_security_rbac_tenant_isolation_sandbox_and_rate_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # 1. Sandbox blocks dangerous imports/builtins and timeouts
    sbx_bad = sandbox_run_python("import subprocess\nsubprocess.run(['echo', 'x'])", "assert True")
    assert not sbx_bad["passed"] and sbx_bad["sandbox_blocked"]

    sbx_bypass = sandbox_run_python("x = getattr(__builtins__, 'open')", "assert True")
    assert not sbx_bypass["passed"] and sbx_bypass["sandbox_blocked"]

    from core.agent_safety import _mock_calculator

    assert _mock_calculator({"expression": "2 + 3 * 4"})["value"] == 14.0
    assert _mock_calculator({"expression": "9**9**9**9"})["status"] == "error"

    sbx_timeout = sandbox_run_python("while True:\n    pass", "assert True", timeout_s=0.6)
    assert not sbx_timeout["passed"] and "Timeout" in str(sbx_timeout["violations"])

    # 2. Path traversal and HF identifier validation
    with pytest.raises(ValueError):
        validate_safe_path("../../Windows/System32/drivers/etc/hosts", allowed_roots=[tmp_path])
    with pytest.raises(ValueError):
        validate_hf_model_id("https://evil.example.com/model")
    with pytest.raises(ValueError):
        validate_hf_model_id("../local/escape")
    assert validate_hf_model_id("sshleifer/tiny-gpt2") == "sshleifer/tiny-gpt2"

    # 3. Rate limiter check
    rl = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0)
    assert rl.check("ip1")[0] is True
    assert rl.check("ip1")[0] is True
    assert rl.check("ip1")[0] is False

    # 4. RBAC & tenant isolation on API routes
    monkeypatch.setenv("AEGIS_AUTH_REQUIRED", "true")
    monkeypatch.setenv(
        "AEGIS_API_KEYS_JSON",
        json.dumps(
            {
                "viewer-tok": {"actor_id": "v1", "role": "viewer"},
                "res-tok": {"actor_id": "r1", "role": "researcher"},
                "scoped-tok": {"actor_id": "s1", "role": "researcher", "tenant_id": "tenant_a"},
            }
        ),
    )

    app = create_research_app(database_url=f"sqlite:///{tmp_path / 'sec.db'}", artifacts_dir=tmp_path / "art", start_worker=False)
    client = TestClient(app)

    assert client.get("/api/v2/overview").status_code == 401
    assert client.get("/api/v2/overview", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/v2/overview", headers={"X-API-Key": "viewer-tok"}).status_code == 200
    assert client.get("/api/v2/overview", headers={"X-API-Key": "scoped-tok", "X-Tenant-Id": "tenant_b"}).status_code == 403
    assert client.get("/api/v2/overview", headers={"X-API-Key": "scoped-tok", "X-Tenant-Id": "tenant_a"}).status_code == 200
    # Viewer cannot upload datasets (403)
    assert (
        client.post(
            "/api/v2/datasets",
            headers={"X-API-Key": "viewer-tok"},
            json={"name": "d", "version": "1", "cases": [{"id": "1", "prompt": "p"}]},
        ).status_code
        == 403
    )
    # Researcher can create in tenant_a, invisible in tenant_b
    res_up = client.post(
        "/api/v2/datasets",
        headers={"X-API-Key": "res-tok", "X-Tenant-Id": "tenant_a"},
        json={"name": "secret_ds", "version": "1", "cases": [{"id": "1", "prompt": "hi"}]},
    )
    assert res_up.status_code == 200
    list_b = client.get("/api/v2/datasets", headers={"X-API-Key": "res-tok", "X-Tenant-Id": "tenant_b"})
    assert all(d["name"] != "secret_ds" for d in list_b.json()["datasets"])
