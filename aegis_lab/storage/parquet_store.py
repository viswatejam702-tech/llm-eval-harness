"""
Columnar Parquet Artifact Writer + Parameterized DuckDB Analytical Engine.
Stores every per-item model output, logprob uncertainty, cohort slice, and dimension score
in Parquet files and slices them directly via DuckDB SQL.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from aegis_lab.security import sha256_file, validate_safe_path

REPO_ROOT = Path(__file__).resolve().parents[2]


def default_artifacts_dir() -> Path:
    custom = os.getenv("AEGIS_ARTIFACTS_DIR", "").strip()
    root = Path(custom) if custom else (REPO_ROOT / "data" / "artifacts")
    root.mkdir(parents=True, exist_ok=True)
    return root


EVAL_ITEM_ARROW_SCHEMA = pa.schema(
    [
        pa.field("run_id", pa.string()),
        pa.field("experiment_id", pa.string()),
        pa.field("seed", pa.int64()),
        pa.field("item_id", pa.string()),
        pa.field("dimension", pa.string()),
        pa.field("cohort", pa.string()),
        pa.field("split", pa.string()),
        pa.field("prompt", pa.string()),
        pa.field("reference", pa.string()),
        pa.field("response", pa.string()),
        pa.field("score", pa.float64()),
        pa.field("passed", pa.bool_()),
        pa.field("confidence", pa.float64()),
        pa.field("token_entropy", pa.float64()),
        pa.field("prompt_tokens", pa.int64()),
        pa.field("completion_tokens", pa.int64()),
        pa.field("latency_ms", pa.float64()),
        pa.field("failure_reason", pa.string()),
        pa.field("metadata_json", pa.string()),
    ]
)


class ParquetAnalyticsStore:
    """Manages Parquet run artifacts and parameterized DuckDB analytical queries."""

    def __init__(self, artifacts_dir: Optional[Path] = None) -> None:
        self.artifacts_dir = (artifacts_dir or default_artifacts_dir()).resolve()
        self.runs_dir = self.artifacts_dir / "parquet" / "runs"
        self.datasets_dir = self.artifacts_dir / "datasets"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)

    def write_run_items(self, run_id: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        out_path = self.runs_dir / f"{run_id}.parquet"
        columns: Dict[str, List[Any]] = {name: [] for name in EVAL_ITEM_ARROW_SCHEMA.names}
        for r in rows:
            columns["run_id"].append(str(r.get("run_id", run_id)))
            columns["experiment_id"].append(str(r.get("experiment_id", "")))
            columns["seed"].append(int(r.get("seed", 42)))
            columns["item_id"].append(str(r.get("item_id", "")))
            columns["dimension"].append(str(r.get("dimension", "factuality")))
            columns["cohort"].append(str(r.get("cohort", "overall")))
            columns["split"].append(str(r.get("split", "test")))
            columns["prompt"].append(str(r.get("prompt", "")))
            columns["reference"].append(str(r.get("reference", "")))
            columns["response"].append(str(r.get("response", "")))
            columns["score"].append(float(r.get("score", 0.0)))
            columns["passed"].append(bool(r.get("passed", False)))
            columns["confidence"].append(float(r.get("confidence", 0.5)))
            columns["token_entropy"].append(float(r.get("token_entropy", 0.0)))
            columns["prompt_tokens"].append(int(r.get("prompt_tokens", 0)))
            columns["completion_tokens"].append(int(r.get("completion_tokens", 0)))
            columns["latency_ms"].append(float(r.get("latency_ms", 0.0)))
            columns["failure_reason"].append(str(r.get("failure_reason", "")))
            meta = r.get("metadata")
            columns["metadata_json"].append(json.dumps(meta if isinstance(meta, dict) else {}, default=str))

        table = pa.table(columns, schema=EVAL_ITEM_ARROW_SCHEMA)
        pq.write_table(table, out_path, compression="zstd")
        digest = sha256_file(out_path)
        return {"parquet_path": str(out_path), "artifact_sha256": digest, "row_count": len(rows)}

    def _connect(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(database=":memory:")

    def _validated_parquet(self, parquet_path: str) -> Optional[str]:
        if not parquet_path:
            return None
        resolved = validate_safe_path(parquet_path, allowed_roots=[self.artifacts_dir])
        if not resolved.exists():
            return None
        return str(resolved)

    def query_run_items(
        self,
        parquet_path: str,
        *,
        dimension: Optional[str] = None,
        cohort: Optional[str] = None,
        passed: Optional[bool] = None,
        limit: int = 200,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        safe_path = self._validated_parquet(parquet_path)
        if not safe_path:
            return []
        clauses = ["1=1"]
        params: List[Any] = [safe_path]
        if dimension:
            clauses.append("dimension = ?")
            params.append(dimension)
        if cohort:
            clauses.append("cohort = ?")
            params.append(cohort)
        if passed is not None:
            clauses.append("passed = ?")
            params.append(bool(passed))

        sql = (
            "SELECT run_id, experiment_id, seed, item_id, dimension, cohort, split, "
            "prompt, reference, response, score, passed, confidence, token_entropy, "
            "prompt_tokens, completion_tokens, latency_ms, failure_reason, metadata_json "
            f"FROM read_parquet(?) WHERE {' AND '.join(clauses)} "
            "ORDER BY dimension, item_id, seed LIMIT ? OFFSET ?"
        )
        params.extend([max(1, min(limit, 1000)), max(0, offset)])
        con = self._connect()
        try:
            cur = con.execute(sql, params)
            cols = [d[0] for d in cur.description]
            out: List[Dict[str, Any]] = []
            for row in cur.fetchall():
                rec = dict(zip(cols, row))
                try:
                    rec["metadata"] = json.loads(rec.pop("metadata_json", "{}") or "{}")
                except json.JSONDecodeError:
                    rec["metadata"] = {}
                out.append(rec)
            return out
        finally:
            con.close()

    def query_dimension_aggregates(self, parquet_path: str) -> List[Dict[str, Any]]:
        safe_path = self._validated_parquet(parquet_path)
        if not safe_path:
            return []
        sql = (
            "SELECT dimension, COUNT(*) AS n, AVG(score) AS mean_score, "
            "AVG(CASE WHEN passed THEN 1.0 ELSE 0.0 END) AS pass_rate, "
            "AVG(latency_ms) AS mean_latency_ms, AVG(confidence) AS mean_confidence "
            "FROM read_parquet(?) GROUP BY dimension ORDER BY dimension"
        )
        con = self._connect()
        try:
            cur = con.execute(sql, [safe_path])
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]
        finally:
            con.close()

    def query_cohort_aggregates(self, parquet_path: str) -> List[Dict[str, Any]]:
        safe_path = self._validated_parquet(parquet_path)
        if not safe_path:
            return []
        sql = (
            "SELECT cohort, dimension, COUNT(*) AS n, AVG(score) AS mean_score, "
            "AVG(CASE WHEN passed THEN 1.0 ELSE 0.0 END) AS pass_rate "
            "FROM read_parquet(?) GROUP BY cohort, dimension ORDER BY cohort, dimension"
        )
        con = self._connect()
        try:
            cur = con.execute(sql, [safe_path])
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]
        finally:
            con.close()

    def query_paired_items(
        self,
        base_parquet: str,
        cand_parquet: str,
        *,
        dimension: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        safe_base = self._validated_parquet(base_parquet)
        safe_cand = self._validated_parquet(cand_parquet)
        if not (safe_base and safe_cand):
            return []
        where_dim = " AND b.dimension = ?" if dimension else ""
        params: List[Any] = [safe_base, safe_cand]
        if dimension:
            params.append(dimension)
        sql = (
            "SELECT b.item_id, b.dimension, b.cohort, b.seed, "
            "b.score AS base_score, c.score AS cand_score, "
            "b.passed AS base_passed, c.passed AS cand_passed, "
            "b.prompt AS prompt, b.reference AS reference, "
            "b.response AS base_response, c.response AS cand_response, "
            "c.failure_reason AS cand_failure_reason "
            "FROM read_parquet(?) b "
            "INNER JOIN read_parquet(?) c "
            "ON b.item_id = c.item_id AND b.dimension = c.dimension AND b.seed = c.seed "
            f"WHERE 1=1 {where_dim} "
            "ORDER BY (c.score - b.score) ASC"
        )
        con = self._connect()
        try:
            cur = con.execute(sql, params)
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]
        finally:
            con.close()
