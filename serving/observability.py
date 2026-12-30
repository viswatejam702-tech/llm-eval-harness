"""
Aegis Harness Run Cost & Observability Tracker
==============================================
Dated pricing table + SQLite persistence for the last 20+ demo runs.
Every cost value is explicitly labeled as an estimate derived from the pricing table.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PRICING_LAST_UPDATED = "2026-12-30"

# USD per 1M tokens (input, output) — estimates only
MODEL_PRICING_PER_1M: Dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-3-5-sonnet-20241022": (3.00, 15.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
    "deepseek-chat": (0.27, 1.10),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "gemini-2.5-flash": (0.15, 0.60),
    "deterministic-local": (0.00, 0.00),
}

_DB_PATH = Path(tempfile.gettempdir()) / "aegis_runs_observability.db"


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost from the dated pricing table (returns 0.0 for unknown/local)."""
    key = (model or "").strip().lower()
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(key, (0.0, 0.0))
    cost = (max(0, input_tokens) * in_rate + max(0, output_tokens) * out_rate) / 1_000_000.0
    return round(cost, 6)


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS run_traces (
            run_id TEXT PRIMARY KEY,
            mode TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            input_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            total_tokens INTEGER NOT NULL,
            estimated_cost_usd REAL NOT NULL,
            latency_ms REAL NOT NULL,
            llm_calls INTEGER NOT NULL,
            tool_calls INTEGER NOT NULL,
            retries INTEGER NOT NULL,
            repairs INTEGER NOT NULL,
            status TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    return conn


def record_run(
    *,
    mode: str,
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    latency_ms: float,
    llm_calls: int,
    tool_calls: int,
    retries: int = 0,
    repairs: int = 0,
    status: str = "completed",
    payload: Optional[Dict[str, Any]] = None,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    rid = run_id or f"run_{uuid.uuid4().hex[:10]}"
    total_tokens = int(input_tokens) + int(output_tokens)
    est_cost = estimate_cost_usd(model, input_tokens, output_tokens)
    now_iso = datetime.now(timezone.utc).isoformat()
    record = {
        "run_id": rid,
        "mode": mode,
        "provider": provider,
        "model": model,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "total_tokens": total_tokens,
        "estimated_cost_usd": est_cost,
        "cost_is_estimate": True,
        "pricing_last_updated": PRICING_LAST_UPDATED,
        "latency_ms": round(float(latency_ms), 2),
        "llm_calls": int(llm_calls),
        "tool_calls": int(tool_calls),
        "retries": int(retries),
        "repairs": int(repairs),
        "status": status,
        "created_at": now_iso,
    }
    try:
        with _conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO run_traces
                (run_id, mode, provider, model, input_tokens, output_tokens, total_tokens,
                 estimated_cost_usd, latency_ms, llm_calls, tool_calls, retries, repairs,
                 status, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    mode,
                    provider,
                    model,
                    record["input_tokens"],
                    record["output_tokens"],
                    total_tokens,
                    est_cost,
                    record["latency_ms"],
                    record["llm_calls"],
                    record["tool_calls"],
                    record["retries"],
                    record["repairs"],
                    status,
                    json.dumps(payload or record),
                    now_iso,
                ),
            )
    except sqlite3.Error:
        pass
    return record


def list_runs(
    limit: int = 20,
    mode: Optional[str] = None,
    model: Optional[str] = None,
) -> List[Dict[str, Any]]:
    clauses: List[str] = []
    params: List[Any] = []
    if mode:
        clauses.append("mode = ?")
        params.append(mode)
    if model:
        clauses.append("model = ?")
        params.append(model)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(max(1, min(limit, 100)))
    try:
        with _conn() as conn:
            rows = conn.execute(
                f"""
                SELECT run_id, mode, provider, model, input_tokens, output_tokens, total_tokens,
                       estimated_cost_usd, latency_ms, llm_calls, tool_calls, retries, repairs,
                       status, created_at
                FROM run_traces
                {where}
                ORDER BY created_at DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        return [
            {**dict(r), "cost_is_estimate": True, "pricing_last_updated": PRICING_LAST_UPDATED}
            for r in rows
        ]
    except sqlite3.Error:
        return []
