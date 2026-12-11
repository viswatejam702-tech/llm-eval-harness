"""
Bounded Async Worker Abstraction, Reproducible Environment Capture,
Idempotent Job Submission, Heartbeats & Crash Recovery for Aegis Research Lab.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import subprocess
import sys
import uuid
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from aegis_lab.adapters.runtime import ModelAdapter, build_model_adapter
from aegis_lab.dimensions.evaluators import evaluate_dimension
from aegis_lab.security import sha256_file
from aegis_lab.stats.science import compose_evaluation_summary
from aegis_lab.storage.database import DatabaseManager
from aegis_lab.storage.models import (
    AuditLogRecord,
    EvalDatasetRecord,
    EvalRunRecord,
    ExperimentRecord,
    WorkerHeartbeatRecord,
    utcnow,
)
from aegis_lab.storage.parquet_store import ParquetAnalyticsStore
from aegis_lab.telemetry import TELEMETRY

REPO_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def capture_environment_metadata() -> Dict[str, Any]:
    """Capture git SHA, lockfile hash, Python/Torch versions, CPU/GPU specs."""
    git_sha = "unknown"
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            git_sha = proc.stdout.strip()
    except Exception:
        pass

    req_path = REPO_ROOT / "requirements.txt"
    lock_sha = sha256_file(req_path) if req_path.exists() else "no_requirements"

    torch_ver = "not_installed"
    cuda_avail = False
    cuda_cnt = 0
    dev_name = "CPU"
    try:
        from importlib.metadata import version

        torch_ver = version("torch")
    except Exception:
        pass
    if "torch" in sys.modules:
        tmod = sys.modules["torch"]
        cuda_avail = bool(tmod.cuda.is_available())
        cuda_cnt = int(tmod.cuda.device_count()) if cuda_avail else 0
        dev_name = tmod.cuda.get_device_name(0) if cuda_avail else "CPU"

    return {
        "git_commit": git_sha,
        "lockfile_sha256": lock_sha,
        "hardware": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count() or 1,
            "torch_version": torch_ver,
            "cuda_available": cuda_avail,
            "cuda_device_count": cuda_cnt,
            "device_name": dev_name,
        },
    }


def recover_orphaned_runs(
    db: Session,
    *,
    lease_grace_seconds: int = 0,
    tenant_id: Optional[str] = None,
) -> int:
    """
    Worker crash recovery: finds RUNNING runs whose lease expired and re-queues them
    (up to attempt_count < 3) or marks them FAILED explicitly with audit logging.
    """
    cutoff = utcnow() - timedelta(seconds=max(0, lease_grace_seconds))
    q = db.query(EvalRunRecord).filter(
        EvalRunRecord.status == "RUNNING",
        EvalRunRecord.lease_expires_at < cutoff,
    )
    if tenant_id is not None:
        q = q.filter(EvalRunRecord.tenant_id == tenant_id)
    orphans = q.all()
    recovered = 0
    for run in orphans:
        if run.attempt_count >= 3:
            run.status = "FAILED"
            run.finished_at = utcnow()
            run.error_message = "Worker lease expired repeatedly (>=3 attempts); marked FAILED safely."
        else:
            run.status = "QUEUED"
            run.worker_id = None
            run.lease_expires_at = None
            run.error_message = "Recovered from orphaned worker lease; re-queued automatically."
        db.add(
            AuditLogRecord(
                tenant_id=run.tenant_id,
                actor_id="worker_recovery",
                actor_role="admin",
                action="eval_run.recover_orphan",
                resource_type="eval_run",
                resource_id=run.id,
                status=run.status,
                details={"attempt_count": run.attempt_count},
            )
        )
        TELEMETRY.inc("runs_recovered", 1)
        recovered += 1
    db.flush()
    return recovered


async def execute_eval_run(
    db_mgr: DatabaseManager,
    store: ParquetAnalyticsStore,
    *,
    run_id: str,
    worker_id: str = "worker_local",
    concurrency: int = 4,
    adapter_override: Optional[ModelAdapter] = None,
) -> Dict[str, Any]:
    """
    Execute an evaluation run deterministically with bounded concurrency,
    per-item Parquet logging, cancellation polling, and statistical summarization.
    """
    with db_mgr.session_scope() as db:
        run = db.get(EvalRunRecord, run_id)
        if run is None:
            raise ValueError(f"EvalRun '{run_id}' not found")
        if run.cancel_requested:
            run.status = "CANCELLED"
            run.finished_at = utcnow()
            return {"run_id": run_id, "status": "CANCELLED"}

        exp = db.get(ExperimentRecord, run.experiment_id)
        ds = db.get(EvalDatasetRecord, exp.dataset_id) if exp else None
        if exp is None or ds is None:
            run.status = "FAILED"
            run.error_message = "Experiment or dataset record missing"
            run.finished_at = utcnow()
            raise ValueError(run.error_message)

        run.status = "RUNNING"
        run.worker_id = worker_id
        run.attempt_count += 1
        run.started_at = run.started_at or utcnow()
        run.lease_expires_at = utcnow() + timedelta(minutes=10)

        cases_raw = json.loads(Path(ds.artifact_path).read_text(encoding="utf-8"))
        target_dims = set(run.dimensions or [])
        if target_dims:
            cases = [c for c in cases_raw if c.get("dimension") in target_dims]
        else:
            cases = cases_raw
        if not cases:
            run.status = "FAILED"
            run.error_message = "No evaluation cases matched requested dimensions"
            run.finished_at = utcnow()
            run.lease_expires_at = None
            return {"run_id": run_id, "status": "FAILED", "parquet_path": "", "artifact_sha256": "", "summary": {"total_items": 0, "limitations": ["No matching items"]}}
        seeds = list(run.seeds or [exp.random_seed])
        decoding = dict(exp.decoding_config or {})

        run.total_items = len(cases) * len(seeds)
        tenant_id = run.tenant_id
        exp_id = exp.id
        adapter = adapter_override or build_model_adapter(
            adapter_type=exp.adapter_type,
            model_id=exp.model_id,
            revision=exp.model_revision,
            base_url=decoding.get("base_url"),
            temperature=float(decoding.get("temperature", 0.0)),
            max_tokens=int(decoding.get("max_new_tokens", 96)),
        )

    sem = asyncio.Semaphore(max(1, concurrency))
    results_rows: List[Dict[str, Any]] = []
    completed = 0
    failed = 0

    with TELEMETRY.span("eval_run.execute", {"run_id": run_id, "experiment_id": exp_id}):
        async def _eval_one(case: Dict[str, Any], seed: int) -> Dict[str, Any]:
            async with sem:
                resp = await adapter.generate(
                    case["prompt"],
                    system_prompt=decoding.get("system_prompt"),
                    temperature=float(decoding.get("temperature", 0.0)),
                    top_p=float(decoding.get("top_p", 1.0)),
                    max_new_tokens=int(decoding.get("max_new_tokens", 96)),
                    seed=seed,
                )
                TELEMETRY.inc("items_evaluated", 1, {"dimension": case["dimension"]})
                TELEMETRY.record_latency(resp.latency_ms, {"model": resp.model_id})
                item_id = str(case.get("item_id") or case.get("id") or "")
                if resp.error:
                    return {
                        "run_id": run_id,
                        "experiment_id": exp_id,
                        "seed": seed,
                        "item_id": item_id,
                        "dimension": case["dimension"],
                        "cohort": case.get("cohort", "overall"),
                        "split": case.get("split", "test"),
                        "prompt": case["prompt"],
                        "reference": case.get("reference", ""),
                        "response": "",
                        "score": 0.0,
                        "passed": False,
                        "confidence": 0.0,
                        "token_entropy": 0.0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "latency_ms": resp.latency_ms,
                        "failure_reason": f"AdapterError: {resp.error}",
                        "metadata": {"error": True},
                    }

                outcome = evaluate_dimension(
                    dimension=case["dimension"],
                    prompt=case["prompt"],
                    response_text=resp.text,
                    reference=case.get("reference", ""),
                    confidence=resp.confidence,
                    expected_spec=case.get("expected_spec"),
                )
                return {
                    "run_id": run_id,
                    "experiment_id": exp_id,
                    "seed": seed,
                    "item_id": item_id,
                    "dimension": case["dimension"],
                    "cohort": case.get("cohort", "overall"),
                    "split": case.get("split", "test"),
                    "prompt": case["prompt"],
                    "reference": case.get("reference", ""),
                    "response": resp.text,
                    "score": float(outcome.score),
                    "passed": bool(outcome.passed),
                    "confidence": float(resp.confidence),
                    "token_entropy": float(resp.token_entropy),
                    "prompt_tokens": int(resp.prompt_tokens),
                    "completion_tokens": int(resp.completion_tokens),
                    "latency_ms": float(resp.latency_ms),
                    "failure_reason": outcome.failure_reason,
                    "metadata": outcome.metadata,
                }

        tasks = [
            _eval_one(case, int(seed))
            for seed in seeds
            for case in cases
        ]
        # Execute in bounded batches so cancellation & progress persist incrementally
        batch_size = max(4, concurrency * 2)
        cancelled = False
        for start in range(0, len(tasks), batch_size):
            with db_mgr.session_scope() as db:
                cur_run = db.get(EvalRunRecord, run_id)
                if cur_run and cur_run.cancel_requested:
                    cancelled = True
                    break
            batch_out = await asyncio.gather(*tasks[start : start + batch_size])
            results_rows.extend(batch_out)
            completed += len(batch_out)
            failed += sum(1 for r in batch_out if r.get("metadata", {}).get("error"))
            with db_mgr.session_scope() as db:
                cur_run = db.get(EvalRunRecord, run_id)
                if cur_run:
                    cur_run.completed_items = completed
                    cur_run.failed_items = failed
                    cur_run.progress_pct = round(100.0 * completed / max(1, cur_run.total_items), 1)
                    cur_run.lease_expires_at = utcnow() + timedelta(minutes=10)

        artifact_meta = store.write_run_items(run_id, results_rows) if results_rows else {}
        summary: Dict[str, Any] = compose_evaluation_summary(results_rows, seeds=seeds) if results_rows else {"total_items": 0, "limitations": ["No items completed"]}

        with db_mgr.session_scope() as db:
            final_run = db.get(EvalRunRecord, run_id)
            if final_run:
                final_run.parquet_path = artifact_meta.get("parquet_path")
                final_run.artifact_sha256 = artifact_meta.get("artifact_sha256")
                final_run.summary_json = summary
                final_run.limitations_json = [str(x) for x in summary.get("limitations", [])]
                final_run.finished_at = utcnow()
                final_run.lease_expires_at = None
                if cancelled:
                    final_run.status = "CANCELLED"
                elif failed == len(results_rows) and len(results_rows) > 0:
                    final_run.status = "FAILED"
                    final_run.error_message = results_rows[0].get("failure_reason", "All adapter items failed")
                    TELEMETRY.inc("runs_failed", 1)
                else:
                    final_run.status = "COMPLETED"
                    final_run.progress_pct = 100.0
                    TELEMETRY.inc("runs_completed", 1)

                db.add(
                    AuditLogRecord(
                        tenant_id=tenant_id,
                        actor_id=worker_id,
                        actor_role="admin",
                        action="eval_run.finished",
                        resource_type="eval_run",
                        resource_id=run_id,
                        status=final_run.status,
                        details={"completed": completed, "failed": failed, "artifact_sha256": final_run.artifact_sha256},
                    )
                )

    return {
        "run_id": run_id,
        "status": "CANCELLED" if cancelled else ("FAILED" if failed == len(results_rows) and len(results_rows) > 0 else "COMPLETED"),
        "parquet_path": artifact_meta.get("parquet_path", ""),
        "artifact_sha256": artifact_meta.get("artifact_sha256", ""),
        "summary": summary,
    }


class WorkerPool:
    """Async background worker loop pulling queued jobs with heartbeats and crash recovery."""

    def __init__(
        self,
        db_mgr: DatabaseManager,
        store: ParquetAnalyticsStore,
        *,
        concurrency: int = 4,
    ) -> None:
        self.db_mgr = db_mgr
        self.store = store
        self.concurrency = concurrency
        self.worker_id = f"worker_{uuid.uuid4().hex[:8]}"
        self._stop_event = asyncio.Event()
        self._task: Optional[asyncio.Task[None]] = None
        self._adapter_overrides: Dict[str, ModelAdapter] = {}

    def register_adapter_override(self, experiment_id: str, adapter: ModelAdapter) -> None:
        self._adapter_overrides[experiment_id] = adapter

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def _beat(self, status: str, active_run_id: Optional[str] = None, processed_delta: int = 0, failed_delta: int = 0) -> None:
        with self.db_mgr.session_scope() as db:
            hb = db.get(WorkerHeartbeatRecord, self.worker_id)
            if hb is None:
                hb = WorkerHeartbeatRecord(
                    worker_id=self.worker_id,
                    status=status,
                    active_run_id=active_run_id,
                    concurrency_limit=self.concurrency,
                    host_info=capture_environment_metadata().get("hardware", {}),
                )
                db.add(hb)
            else:
                hb.status = status
                hb.active_run_id = active_run_id
                hb.processed_jobs += processed_delta
                hb.failed_jobs += failed_delta
                hb.last_heartbeat_at = utcnow()

    async def process_once(self) -> Optional[str]:
        run_id: Optional[str] = None
        exp_id: str = ""
        with self.db_mgr.session_scope() as db:
            recover_orphaned_runs(db)
            candidate = (
                db.query(EvalRunRecord)
                .filter(EvalRunRecord.status == "QUEUED", EvalRunRecord.cancel_requested.is_(False))
                .order_by(EvalRunRecord.created_at.asc())
                .first()
            )
            if candidate is not None:
                claimed = (
                    db.query(EvalRunRecord)
                    .filter(
                        EvalRunRecord.id == candidate.id,
                        EvalRunRecord.status == "QUEUED",
                        EvalRunRecord.cancel_requested.is_(False),
                    )
                    .update(
                        {
                            "status": "RUNNING",
                            "worker_id": self.worker_id,
                            "lease_expires_at": utcnow() + timedelta(minutes=10),
                        },
                        synchronize_session=False,
                    )
                )
                if claimed == 1:
                    run_id = candidate.id
                    exp_id = candidate.experiment_id

        if not run_id:
            self._beat("IDLE", None)
            return None

        self._beat("BUSY", run_id)
        try:
            res = await execute_eval_run(
                self.db_mgr,
                self.store,
                run_id=run_id,
                worker_id=self.worker_id,
                concurrency=self.concurrency,
                adapter_override=self._adapter_overrides.get(exp_id),
            )
            failed_inc = 1 if res["status"] == "FAILED" else 0
            self._beat("IDLE", None, processed_delta=1, failed_delta=failed_inc)
        except Exception as exc:
            with self.db_mgr.session_scope() as db:
                r = db.get(EvalRunRecord, run_id)
                if r:
                    r.status = "FAILED"
                    r.error_message = f"{type(exc).__name__}: {exc}"
                    r.finished_at = utcnow()
            self._beat("IDLE", None, processed_delta=1, failed_delta=1)
        return run_id

    async def _loop(self) -> None:
        self._beat("IDLE", None)
        while not self._stop_event.is_set():
            try:
                processed = await self.process_once()
                if processed is None:
                    await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                TELEMETRY.logger.warning("Worker loop error: %s", exc)
                await asyncio.sleep(1.0)
