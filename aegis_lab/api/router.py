"""
FastAPI Router for Aegis Research Lab (`/api/v2/*`):
  - Overview & OpenTelemetry snapshot
  - Datasets (register, list, seed built-in 12-dim suite, contamination check)
  - Experiment Registry (immutable hashed configs, hardware/git/lockfile provenance)
  - Evaluation Runs (idempotent queued submission, synchronous trigger option, cancel, DuckDB slicing, failures)
  - Checkpoint Comparison & Regression Alerts
  - Statistical & Calibration Analysis (bootstrap CI, ECE/Brier/AUROC, Cohen/Fleiss Kappa, drift)
  - Worker Monitoring & Audit Logs
  - Exportable Research Reports (JSON / Markdown / CSV / HTML)
"""

from __future__ import annotations

import csv
import io
import json
import threading
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from aegis_lab.datasets.catalog import build_post_training_suite, validate_and_parse_cases
from aegis_lab.dimensions.evaluators import ALL_DIMENSIONS
from aegis_lab.regression.engine import compare_eval_runs, detect_evaluator_drift
from aegis_lab.security import (
    ActorContext,
    AuthError,
    SlidingWindowRateLimiter,
    authenticate_request,
    sha256_json,
)
from aegis_lab.stats.science import check_contamination
from aegis_lab.storage.database import DatabaseManager
from aegis_lab.storage.models import (
    AuditLogRecord,
    CalibrationSampleRecord,
    EvalDatasetRecord,
    EvalRunRecord,
    ExperimentRecord,
    RegressionAlertRecord,
    WorkerHeartbeatRecord,
)
from aegis_lab.storage.parquet_store import ParquetAnalyticsStore
from aegis_lab.telemetry import TELEMETRY
from aegis_lab.workers.runner import (
    WorkerPool,
    capture_environment_metadata,
    execute_eval_run,
    recover_orphaned_runs,
)
from aegis_lab.safety.owasp_taxonomy import get_category as get_owasp_category, get_taxonomy_dict
from core.calibration import compute_cohens_kappa


class DatasetCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=160)
    version: str = Field(default="1.0.0", max_length=48)
    source: str = Field(default="custom_upload", max_length=240)
    cases: List[Dict[str, Any]] = Field(min_length=1)
    reference_corpora: List[str] = Field(default_factory=list)


class ExperimentCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=180)
    model_id: str = Field(min_length=2, max_length=200)
    model_revision: str = Field(default="main", max_length=120)
    adapter_type: str = Field(default="local_hf", max_length=64)
    tokenizer_id: Optional[str] = Field(default=None, max_length=200)
    checkpoint_tag: str = Field(default="checkpoint-0", max_length=120)
    dataset_id: str = Field(min_length=3, max_length=64)
    prompt_template_version: str = Field(default="v1.0", max_length=64)
    prompt_template_text: str = Field(default="{prompt}")
    evaluator_version: str = Field(default="aegis-eval-3.0", max_length=64)
    decoding_config: Dict[str, Any] = Field(default_factory=lambda: {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 96})
    random_seed: int = 42
    notes: str = Field(default="", max_length=2000)


class RunSubmitRequest(BaseModel):
    experiment_id: str = Field(min_length=3, max_length=64)
    dimensions: List[str] = Field(default_factory=list)
    seeds: List[int] = Field(default_factory=lambda: [42], min_length=1, max_length=5)
    idempotency_key: Optional[str] = Field(default=None, max_length=128)
    execute_immediately: bool = False


class CompareRunsRequest(BaseModel):
    baseline_run_id: str = Field(min_length=3, max_length=64)
    candidate_run_id: str = Field(min_length=3, max_length=64)
    thresholds: Optional[Dict[str, float]] = None
    alpha: float = Field(default=0.05, gt=0.0, lt=0.5)
    persist_alerts: bool = True


class CalibrationSampleCreateRequest(BaseModel):
    run_id: Optional[str] = None
    item_id: str = Field(min_length=1, max_length=80)
    dimension: str = Field(default="factuality", max_length=64)
    human_label: int = Field(ge=0, le=1)
    judge_label: int = Field(ge=0, le=1)
    annotator_id: str = Field(default="expert_1", max_length=80)
    judge_version: str = Field(default="aegis-judge-v3", max_length=64)
    rationale: str = Field(default="", max_length=1000)


_SEED_LOCK = threading.Lock()


def _seed_default_dataset(db: Session, store: ParquetAnalyticsStore, tenant_id: str) -> EvalDatasetRecord:
    existing = (
        db.query(EvalDatasetRecord)
        .filter(EvalDatasetRecord.tenant_id == tenant_id, EvalDatasetRecord.name == "aegis_post_train_suite")
        .first()
    )
    if existing is not None:
        return existing

    with _SEED_LOCK:
        existing = (
            db.query(EvalDatasetRecord)
            .filter(EvalDatasetRecord.tenant_id == tenant_id, EvalDatasetRecord.name == "aegis_post_train_suite")
            .first()
        )
        if existing is not None:
            return existing

        raw_cases = build_post_training_suite()
        parsed = validate_and_parse_cases(raw_cases)
        artifact_path = store.datasets_dir / f"{tenant_id}_aegis_post_train_suite_v1.json"
        artifact_path.write_text(json.dumps(parsed["cases"], indent=2), encoding="utf-8")
        ds = EvalDatasetRecord(
            tenant_id=tenant_id,
            name="aegis_post_train_suite",
            version="1.0.0",
            source="curated_12_dimension_benchmark",
            dimensions=parsed["dimensions"],
            splits_summary=parsed["splits_summary"],
            item_count=parsed["item_count"],
            content_sha256=parsed["content_sha256"],
            contamination_report={"status": "curated_internal", "exact_matches": 0, "ngram_flagged": 0, "contamination_rate": 0.0},
            artifact_path=str(artifact_path),
        )
        try:
            with db.begin_nested():
                db.add(ds)
                db.flush()
            return ds
        except IntegrityError:
            reread = (
                db.query(EvalDatasetRecord)
                .filter(EvalDatasetRecord.tenant_id == tenant_id, EvalDatasetRecord.name == "aegis_post_train_suite")
                .first()
            )
            if reread is None:
                raise
            return reread


def create_research_lab_router(
    *,
    db_mgr: DatabaseManager,
    store: ParquetAnalyticsStore,
    worker_pool: WorkerPool,
) -> APIRouter:
    router = APIRouter(prefix="/api/v2", tags=["aegis-research-lab"])
    limiter = SlidingWindowRateLimiter(max_requests=240, window_seconds=60.0)

    def get_db():
        with db_mgr.session_scope() as session:
            yield session

    def _auth_dep(min_role: str = "viewer"):
        def _inner(
            request: Request,
            authorization: Optional[str] = Header(default=None),
            x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
            x_tenant_id: Optional[str] = Header(default="default", alias="X-Tenant-Id"),
        ) -> ActorContext:
            client_ip = request.client.host if request.client else "unknown"
            allowed, _ = limiter.check(client_ip)
            if not allowed:
                raise HTTPException(status_code=429, detail="Rate limit exceeded")
            try:
                return authenticate_request(
                    api_key=x_api_key or authorization,
                    tenant_header=x_tenant_id,
                    min_role=min_role,
                )
            except AuthError as exc:
                raise HTTPException(status_code=401 if "required" in str(exc).lower() or "invalid" in str(exc).lower() else 403, detail=str(exc))

        return _inner

    def _audit(db: Session, actor: ActorContext, action: str, rtype: str, rid: str, details: Dict[str, Any]) -> None:
        db.add(
            AuditLogRecord(
                tenant_id=actor.tenant_id,
                actor_id=actor.actor_id,
                actor_role=actor.role,
                action=action,
                resource_type=rtype,
                resource_id=rid,
                status="ALLOWED",
                details=details,
            )
        )

    # ─── 1. Overview & Telemetry ──────────────────────────────────────────────
    @router.get("/overview")
    def get_research_overview(
        actor: ActorContext = Depends(_auth_dep("viewer")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        _seed_default_dataset(db, store, actor.tenant_id)
        exps = db.query(ExperimentRecord).filter(ExperimentRecord.tenant_id == actor.tenant_id).order_by(ExperimentRecord.created_at.desc()).all()
        runs = db.query(EvalRunRecord).filter(EvalRunRecord.tenant_id == actor.tenant_id).order_by(EvalRunRecord.created_at.desc()).all()
        alerts = db.query(RegressionAlertRecord).filter(RegressionAlertRecord.tenant_id == actor.tenant_id).order_by(RegressionAlertRecord.created_at.desc()).all()
        datasets = db.query(EvalDatasetRecord).filter(EvalDatasetRecord.tenant_id == actor.tenant_id).all()
        workers = db.query(WorkerHeartbeatRecord).all()

        completed_runs = [r for r in runs if r.status == "COMPLETED"]
        open_alerts = [a for a in alerts if not a.resolved]

        return {
            "tenant_id": actor.tenant_id,
            "dimensions_supported": list(ALL_DIMENSIONS),
            "counts": {
                "datasets": len(datasets),
                "experiments": len(exps),
                "runs_total": len(runs),
                "runs_completed": len(completed_runs),
                "runs_running": sum(1 for r in runs if r.status == "RUNNING"),
                "runs_failed": sum(1 for r in runs if r.status == "FAILED"),
                "open_regression_alerts": len(open_alerts),
                "active_workers": len(workers),
            },
            "recent_runs": [
                {
                    "id": r.id,
                    "experiment_id": r.experiment_id,
                    "status": r.status,
                    "progress_pct": r.progress_pct,
                    "summary": r.summary_json,
                    "created_at": r.created_at.isoformat(),
                }
                for r in runs[:10]
            ],
            "telemetry": TELEMETRY.snapshot(),
            "environment": capture_environment_metadata(),
        }

    # ─── 2. Datasets & Contamination ──────────────────────────────────────────
    @router.get("/datasets")
    def list_datasets(
        actor: ActorContext = Depends(_auth_dep("viewer")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        _seed_default_dataset(db, store, actor.tenant_id)
        rows = db.query(EvalDatasetRecord).filter(EvalDatasetRecord.tenant_id == actor.tenant_id).order_by(EvalDatasetRecord.created_at.desc()).all()
        return {
            "datasets": [
                {
                    "id": d.id,
                    "name": d.name,
                    "version": d.version,
                    "source": d.source,
                    "dimensions": d.dimensions,
                    "splits_summary": d.splits_summary,
                    "item_count": d.item_count,
                    "content_sha256": d.content_sha256,
                    "contamination_report": d.contamination_report,
                    "created_at": d.created_at.isoformat(),
                }
                for d in rows
            ]
        }

    @router.post("/datasets")
    def create_dataset(
        payload: DatasetCreateRequest,
        actor: ActorContext = Depends(_auth_dep("researcher")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        try:
            parsed = validate_and_parse_cases(payload.cases)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        existing = (
            db.query(EvalDatasetRecord)
            .filter(EvalDatasetRecord.tenant_id == actor.tenant_id, EvalDatasetRecord.name == payload.name, EvalDatasetRecord.version == payload.version)
            .first()
        )
        if existing:
            raise HTTPException(status_code=409, detail=f"Dataset '{payload.name}@{payload.version}' already exists")

        contam = check_contamination([c["prompt"] for c in parsed["cases"]], payload.reference_corpora)
        safe_name = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in payload.name)
        safe_ver = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in payload.version)
        artifact_path = store.datasets_dir / f"{actor.tenant_id}_{safe_name}_{safe_ver}.json"
        artifact_path.write_text(json.dumps(parsed["cases"], indent=2), encoding="utf-8")

        ds = EvalDatasetRecord(
            tenant_id=actor.tenant_id,
            name=payload.name,
            version=payload.version,
            source=payload.source,
            dimensions=parsed["dimensions"],
            splits_summary=parsed["splits_summary"],
            item_count=parsed["item_count"],
            content_sha256=parsed["content_sha256"],
            contamination_report=contam,
            artifact_path=str(artifact_path),
        )
        db.add(ds)
        db.flush()
        _audit(db, actor, "dataset.create", "dataset", ds.id, {"name": ds.name, "version": ds.version})
        return {"id": ds.id, "name": ds.name, "version": ds.version, "item_count": ds.item_count, "content_sha256": ds.content_sha256, "contamination_report": contam}

    # ─── 3. Immutable Experiment Registry ─────────────────────────────────────
    @router.get("/experiments")
    def list_experiments(
        actor: ActorContext = Depends(_auth_dep("viewer")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        rows = db.query(ExperimentRecord).filter(ExperimentRecord.tenant_id == actor.tenant_id).order_by(ExperimentRecord.created_at.desc()).all()
        return {
            "experiments": [
                {
                    "id": e.id,
                    "name": e.name,
                    "model_id": e.model_id,
                    "model_revision": e.model_revision,
                    "adapter_type": e.adapter_type,
                    "tokenizer_id": e.tokenizer_id,
                    "checkpoint_tag": e.checkpoint_tag,
                    "dataset_id": e.dataset_id,
                    "dataset_version": e.dataset_version,
                    "prompt_template_version": e.prompt_template_version,
                    "evaluator_version": e.evaluator_version,
                    "decoding_config": e.decoding_config,
                    "random_seed": e.random_seed,
                    "git_commit": e.git_commit,
                    "lockfile_sha256": e.lockfile_sha256,
                    "hardware_metadata": e.hardware_metadata,
                    "config_sha256": e.config_sha256,
                    "notes": e.notes,
                    "created_at": e.created_at.isoformat(),
                }
                for e in rows
            ]
        }

    @router.post("/experiments")
    def register_experiment(
        payload: ExperimentCreateRequest,
        actor: ActorContext = Depends(_auth_dep("researcher")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        ds = db.query(EvalDatasetRecord).filter(EvalDatasetRecord.id == payload.dataset_id, EvalDatasetRecord.tenant_id == actor.tenant_id).first()
        if ds is None:
            raise HTTPException(status_code=404, detail="Dataset not found for tenant")

        env = capture_environment_metadata()
        prompt_sha = sha256_json(payload.prompt_template_text)
        config_sha = sha256_json(
            {
                "model_id": payload.model_id,
                "model_revision": payload.model_revision,
                "adapter_type": payload.adapter_type,
                "checkpoint_tag": payload.checkpoint_tag,
                "dataset_sha": ds.content_sha256,
                "prompt_sha": prompt_sha,
                "evaluator_version": payload.evaluator_version,
                "decoding": payload.decoding_config,
                "seed": payload.random_seed,
            }
        )
        exp = ExperimentRecord(
            tenant_id=actor.tenant_id,
            name=payload.name,
            model_id=payload.model_id,
            model_revision=payload.model_revision,
            adapter_type=payload.adapter_type,
            tokenizer_id=payload.tokenizer_id or payload.model_id,
            checkpoint_tag=payload.checkpoint_tag,
            dataset_id=ds.id,
            dataset_version=ds.version,
            prompt_template_version=payload.prompt_template_version,
            prompt_template_sha256=prompt_sha,
            evaluator_version=payload.evaluator_version,
            decoding_config=payload.decoding_config,
            random_seed=payload.random_seed,
            git_commit=env["git_commit"],
            lockfile_sha256=env["lockfile_sha256"],
            hardware_metadata=env["hardware"],
            config_sha256=config_sha,
            notes=payload.notes,
            created_by=actor.actor_id,
        )
        db.add(exp)
        db.flush()
        _audit(db, actor, "experiment.register", "experiment", exp.id, {"model_id": exp.model_id, "config_sha256": config_sha})
        return {"id": exp.id, "config_sha256": config_sha, "git_commit": exp.git_commit, "hardware_metadata": exp.hardware_metadata}

    # ─── 4. Evaluation Runs, DuckDB Slicing, Failures & Exports ───────────────
    @router.get("/runs")
    def list_runs(
        experiment_id: Optional[str] = Query(default=None),
        actor: ActorContext = Depends(_auth_dep("viewer")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        q = db.query(EvalRunRecord).filter(EvalRunRecord.tenant_id == actor.tenant_id)
        if experiment_id:
            q = q.filter(EvalRunRecord.experiment_id == experiment_id)
        rows = q.order_by(EvalRunRecord.created_at.desc()).limit(100).all()
        exp_map = {e.id: e for e in db.query(ExperimentRecord).filter(ExperimentRecord.tenant_id == actor.tenant_id).all()}
        return {
            "runs": [
                {
                    "id": r.id,
                    "experiment_id": r.experiment_id,
                    "experiment_name": exp_map[r.experiment_id].name if r.experiment_id in exp_map else "",
                    "model_id": exp_map[r.experiment_id].model_id if r.experiment_id in exp_map else "",
                    "checkpoint_tag": exp_map[r.experiment_id].checkpoint_tag if r.experiment_id in exp_map else "",
                    "status": r.status,
                    "dimensions": r.dimensions,
                    "seeds": r.seeds,
                    "total_items": r.total_items,
                    "completed_items": r.completed_items,
                    "failed_items": r.failed_items,
                    "progress_pct": r.progress_pct,
                    "artifact_sha256": r.artifact_sha256,
                    "summary": r.summary_json,
                    "limitations": r.limitations_json,
                    "error_message": r.error_message,
                    "created_at": r.created_at.isoformat(),
                    "finished_at": r.finished_at.isoformat() if r.finished_at else None,
                }
                for r in rows
            ]
        }

    @router.post("/runs")
    async def submit_eval_run(
        payload: RunSubmitRequest,
        background_tasks: BackgroundTasks,
        actor: ActorContext = Depends(_auth_dep("researcher")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        if payload.idempotency_key:
            existing = (
                db.query(EvalRunRecord)
                .filter(EvalRunRecord.tenant_id == actor.tenant_id, EvalRunRecord.idempotency_key == payload.idempotency_key)
                .first()
            )
            if existing is not None:
                return {"id": existing.id, "status": existing.status, "idempotent_replay": True, "summary": existing.summary_json}

        exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == payload.experiment_id, ExperimentRecord.tenant_id == actor.tenant_id).first()
        if exp is None:
            raise HTTPException(status_code=404, detail="Experiment not found for tenant")

        for d in payload.dimensions:
            if d not in ALL_DIMENSIONS:
                raise HTTPException(status_code=400, detail=f"Unsupported dimension '{d}'")

        run = EvalRunRecord(
            tenant_id=actor.tenant_id,
            experiment_id=exp.id,
            idempotency_key=payload.idempotency_key,
            status="RUNNING" if payload.execute_immediately else "QUEUED",
            worker_id="sync_executor" if payload.execute_immediately else None,
            dimensions=payload.dimensions or list(ALL_DIMENSIONS),
            seeds=payload.seeds,
        )
        try:
            with db.begin_nested():
                db.add(run)
                db.flush()
        except IntegrityError:
            if payload.idempotency_key:
                existing = (
                    db.query(EvalRunRecord)
                    .filter(EvalRunRecord.tenant_id == actor.tenant_id, EvalRunRecord.idempotency_key == payload.idempotency_key)
                    .first()
                )
                if existing is not None:
                    return {"id": existing.id, "status": existing.status, "idempotent_replay": True, "summary": existing.summary_json}
            raise
        run_id = run.id
        _audit(db, actor, "eval_run.submit", "eval_run", run_id, {"experiment_id": exp.id, "seeds": payload.seeds})
        TELEMETRY.inc("runs_submitted", 1)

        if payload.execute_immediately:
            # Release commit while run is already marked RUNNING so background workers never double-claim
            db.commit()
            res = await execute_eval_run(db_mgr, store, run_id=run_id, worker_id="sync_executor")
            return {"id": run_id, "status": res["status"], "idempotent_replay": False, "summary": res.get("summary", {})}

        return {"id": run_id, "status": "QUEUED", "idempotent_replay": False}

    @router.get("/runs/{run_id}")
    def get_run_detail(
        run_id: str,
        dimension: Optional[str] = Query(default=None),
        cohort: Optional[str] = Query(default=None),
        passed: Optional[bool] = Query(default=None),
        limit: int = Query(default=150, ge=1, le=500),
        actor: ActorContext = Depends(_auth_dep("viewer")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        run = db.query(EvalRunRecord).filter(EvalRunRecord.id == run_id, EvalRunRecord.tenant_id == actor.tenant_id).first()
        if run is None:
            raise HTTPException(status_code=404, detail="Evaluation run not found")
        exp = db.get(ExperimentRecord, run.experiment_id)
        items = store.query_run_items(run.parquet_path or "", dimension=dimension, cohort=cohort, passed=passed, limit=limit)
        cohorts = store.query_cohort_aggregates(run.parquet_path or "")
        return {
            "run": {
                "id": run.id,
                "experiment_id": run.experiment_id,
                "status": run.status,
                "seeds": run.seeds,
                "total_items": run.total_items,
                "completed_items": run.completed_items,
                "failed_items": run.failed_items,
                "progress_pct": run.progress_pct,
                "parquet_path": run.parquet_path,
                "artifact_sha256": run.artifact_sha256,
                "summary": run.summary_json,
                "limitations": run.limitations_json,
                "error_message": run.error_message,
                "created_at": run.created_at.isoformat(),
                "finished_at": run.finished_at.isoformat() if run.finished_at else None,
            },
            "experiment": {
                "name": exp.name,
                "model_id": exp.model_id,
                "adapter_type": exp.adapter_type,
                "checkpoint_tag": exp.checkpoint_tag,
                "config_sha256": exp.config_sha256,
                "git_commit": exp.git_commit,
                "hardware_metadata": exp.hardware_metadata,
            } if exp else None,
            "cohorts": cohorts,
            "items": items,
        }

    @router.post("/runs/{run_id}/cancel")
    def cancel_run(
        run_id: str,
        actor: ActorContext = Depends(_auth_dep("researcher")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        run = db.query(EvalRunRecord).filter(EvalRunRecord.id == run_id, EvalRunRecord.tenant_id == actor.tenant_id).first()
        if run is None:
            raise HTTPException(status_code=404, detail="Evaluation run not found")
        run.cancel_requested = True
        if run.status == "QUEUED":
            run.status = "CANCELLED"
        _audit(db, actor, "eval_run.cancel", "eval_run", run_id, {"status": run.status})
        return {"id": run.id, "status": run.status, "cancel_requested": True}

    @router.get("/runs/{run_id}/export")
    def export_run_report(
        run_id: str,
        fmt: str = Query(default="json", pattern="^(json|markdown|csv)$"),
        actor: ActorContext = Depends(_auth_dep("viewer")),
        db: Session = Depends(get_db),
    ) -> Response:
        run = db.query(EvalRunRecord).filter(EvalRunRecord.id == run_id, EvalRunRecord.tenant_id == actor.tenant_id).first()
        if run is None:
            raise HTTPException(status_code=404, detail="Evaluation run not found")
        exp = db.get(ExperimentRecord, run.experiment_id)
        items = store.query_run_items(run.parquet_path or "", limit=1000)

        def _csv_cell(v: Any) -> Any:
            s = str(v)
            return f"'{s}" if s and s[0] in ("=", "+", "-", "@", "\t", "\r") else v

        if fmt == "csv":
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(["item_id", "dimension", "cohort", "seed", "passed", "score", "confidence", "latency_ms", "failure_reason"])
            for it in items:
                writer.writerow([
                    _csv_cell(it["item_id"]),
                    it["dimension"],
                    _csv_cell(it["cohort"]),
                    it["seed"],
                    it["passed"],
                    it["score"],
                    it["confidence"],
                    it["latency_ms"],
                    _csv_cell(it["failure_reason"]),
                ])
            return Response(content=buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": f"attachment; filename=aegis_{run_id}.csv"})

        if fmt == "markdown":
            dims = run.summary_json.get("dimensions", {})
            lines = [
                f"# Aegis Research Lab Report — {exp.name if exp else run.experiment_id}",
                "",
                f"- **Run ID:** `{run.id}` (`{run.status}`)",
                f"- **Model:** `{exp.model_id if exp else ''}` (`{exp.checkpoint_tag if exp else ''}`)",
                f"- **Config SHA-256:** `{exp.config_sha256 if exp else ''}`",
                f"- **Artifact SHA-256:** `{run.artifact_sha256 or 'N/A'}`",
                f"- **Mean Score:** `{run.summary_json.get('mean_score')}` (95% CI `{run.summary_json.get('ci_95')}`)",
                "",
                "## Dimension Breakdown",
                "| Dimension | N | Mean Score | 95% CI | Pass Rate | Mean Latency (ms) |",
                "|---|---|---|---|---|---|",
            ]
            for dname, dvals in sorted(dims.items()):
                lines.append(f"| {dname} | {dvals['n']} | {dvals['mean_score']} | {dvals['ci_95']} | {dvals['pass_rate']} | {dvals['mean_latency_ms']} |")
            if run.limitations_json:
                lines.extend(["", "## Explicit Limitations", *[f"- {lim}" for lim in run.limitations_json]])
            return PlainTextResponse(content="\n".join(lines), media_type="text/markdown")

        return Response(
            content=json.dumps({"run_id": run.id, "experiment": exp.name if exp else "", "config_sha256": exp.config_sha256 if exp else "", "summary": run.summary_json, "items": items}, indent=2),
            media_type="application/json",
        )

    # ─── 5. Comparison & Regression Explorer ──────────────────────────────────
    @router.post("/compare")
    def compare_runs(
        payload: CompareRunsRequest,
        actor: ActorContext = Depends(_auth_dep("researcher")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        base = db.query(EvalRunRecord).filter(EvalRunRecord.id == payload.baseline_run_id, EvalRunRecord.tenant_id == actor.tenant_id).first()
        cand = db.query(EvalRunRecord).filter(EvalRunRecord.id == payload.candidate_run_id, EvalRunRecord.tenant_id == actor.tenant_id).first()
        if not base or not cand:
            raise HTTPException(status_code=404, detail="Baseline or candidate run not found")
        try:
            report = compare_eval_runs(
                db,
                store,
                tenant_id=actor.tenant_id,
                baseline_run=base,
                candidate_run=cand,
                thresholds=payload.thresholds,
                alpha=payload.alpha,
                persist_alerts=payload.persist_alerts,
            )
            _audit(db, actor, "eval_run.compare", "regression_comparison", f"{base.id}..{cand.id}", {"regressions": report["regressions_count"]})
            return report
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/regressions")
    def list_regression_alerts(
        actor: ActorContext = Depends(_auth_dep("viewer")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        rows = db.query(RegressionAlertRecord).filter(RegressionAlertRecord.tenant_id == actor.tenant_id).order_by(RegressionAlertRecord.created_at.desc()).limit(100).all()
        return {
            "alerts": [
                {
                    "id": a.id,
                    "baseline_run_id": a.baseline_run_id,
                    "candidate_run_id": a.candidate_run_id,
                    "dimension": a.dimension,
                    "cohort": a.cohort,
                    "severity": a.severity,
                    "delta": a.delta,
                    "p_value_adjusted": a.p_value_adjusted,
                    "effect_size": a.effect_size,
                    "classification": a.classification,
                    "explanation": a.explanation,
                    "supporting_examples": a.supporting_examples,
                    "resolved": a.resolved,
                    "created_at": a.created_at.isoformat(),
                }
                for a in rows
            ]
        }

    # ─── 6. Statistical & Judge Calibration Analysis ──────────────────────────
    @router.post("/calibration/samples")
    def add_calibration_sample(
        payload: CalibrationSampleCreateRequest,
        actor: ActorContext = Depends(_auth_dep("researcher")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        rec = CalibrationSampleRecord(
            tenant_id=actor.tenant_id,
            run_id=payload.run_id,
            item_id=payload.item_id,
            dimension=payload.dimension,
            human_label=payload.human_label,
            judge_label=payload.judge_label,
            annotator_id=payload.annotator_id,
            judge_version=payload.judge_version,
            rationale=payload.rationale,
        )
        db.add(rec)
        db.flush()
        return {"id": rec.id}

    @router.get("/calibration/summary")
    def get_calibration_summary(
        baseline_judge: str = Query(default="aegis-judge-v2"),
        candidate_judge: str = Query(default="aegis-judge-v3"),
        actor: ActorContext = Depends(_auth_dep("viewer")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        rows = db.query(CalibrationSampleRecord).filter(CalibrationSampleRecord.tenant_id == actor.tenant_id).all()
        human = [r.human_label for r in rows]
        judge = [r.judge_label for r in rows]
        kappa = compute_cohens_kappa(human, judge) if rows else {"kappa": 0.0, "interpretation": "No calibration samples persisted", "total_items": 0}
        drift = detect_evaluator_drift(db, tenant_id=actor.tenant_id, baseline_judge=baseline_judge, candidate_judge=candidate_judge)
        return {"sample_count": len(rows), "cohens_kappa": kappa, "evaluator_drift": drift}

    # ─── 7. Workers, Crash Recovery & Audit Logs ──────────────────────────────
    @router.get("/workers")
    def list_workers(
        actor: ActorContext = Depends(_auth_dep("viewer")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        rows = db.query(WorkerHeartbeatRecord).all()
        return {
            "workers": [
                {
                    "worker_id": w.worker_id,
                    "status": w.status,
                    "active_run_id": w.active_run_id,
                    "concurrency_limit": w.concurrency_limit,
                    "processed_jobs": w.processed_jobs,
                    "failed_jobs": w.failed_jobs,
                    "host_info": w.host_info,
                    "last_heartbeat_at": w.last_heartbeat_at.isoformat(),
                }
                for w in rows
            ],
            "telemetry": TELEMETRY.snapshot(),
        }

    @router.post("/workers/recover")
    def trigger_worker_recovery(
        actor: ActorContext = Depends(_auth_dep("researcher")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        scope_tenant = None if actor.role == "admin" else actor.tenant_id
        count = recover_orphaned_runs(db, tenant_id=scope_tenant)
        return {"recovered_runs": count}

    @router.get("/audit-logs")
    def list_audit_logs(
        actor: ActorContext = Depends(_auth_dep("viewer")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        rows = (
            db.query(AuditLogRecord)
            .filter(AuditLogRecord.tenant_id == actor.tenant_id)
            .order_by(AuditLogRecord.created_at.desc())
            .limit(100)
            .all()
        )
        return {
            "audit_logs": [
                {
                    "id": a.id,
                    "actor_id": a.actor_id,
                    "actor_role": a.actor_role,
                    "action": a.action,
                    "resource_type": a.resource_type,
                    "resource_id": a.resource_id,
                    "status": a.status,
                    "details": a.details,
                    "created_at": a.created_at.isoformat(),
                }
                for a in rows
            ]
        }

    @router.get("/safety/taxonomy")
    def list_safety_taxonomy() -> Dict[str, Any]:
        return get_taxonomy_dict()

    @router.get("/safety/taxonomy/{code_or_slug}")
    def get_safety_taxonomy_item(code_or_slug: str) -> Dict[str, Any]:
        item = get_owasp_category(code_or_slug)
        if item is None:
            raise HTTPException(status_code=404, detail=f"OWASP category '{code_or_slug}' not found.")
        from dataclasses import asdict
        return {"category": asdict(item)}

    return router
