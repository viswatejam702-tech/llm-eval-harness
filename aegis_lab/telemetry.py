"""
Structured JSON Logging & OpenTelemetry Observability for Aegis Research Lab.
Captures distributed spans, counters, and latency histograms without leaking credentials.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, Optional

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider


class StructuredJsonFormatter(logging.Formatter):
    """Formats every log record cleanly as single-line JSON for log aggregators."""

    REDACT_KEYS = ("api_key", "authorization", "secret", "password", "token")

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "structured_fields", None)
        if isinstance(extra, dict):
            for k, v in extra.items():
                if any(rk in k.lower() for rk in self.REDACT_KEYS):
                    payload[k] = "[REDACTED]"
                else:
                    payload[k] = v
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_structured_logger(name: str = "aegis_lab") -> logging.Logger:
    log = logging.getLogger(name)
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(StructuredJsonFormatter())
        log.addHandler(handler)
        log.setLevel(getattr(logging, os.getenv("AEGIS_LOG_LEVEL", "INFO").upper(), logging.INFO))
        log.propagate = False
    return log


_resource = Resource.create({"service.name": os.getenv("OTEL_SERVICE_NAME", "aegis-research-lab")})
if not isinstance(trace.get_tracer_provider(), TracerProvider):
    trace.set_tracer_provider(TracerProvider(resource=_resource))
if not isinstance(metrics.get_meter_provider(), MeterProvider):
    metrics.set_meter_provider(MeterProvider(resource=_resource))

_tracer = trace.get_tracer("aegis_lab")
_meter = metrics.get_meter("aegis_lab")
_eval_runs_counter = _meter.create_counter("aegis_eval_runs_total", description="Total evaluation runs processed")
_eval_items_counter = _meter.create_counter("aegis_eval_items_total", description="Total evaluated prompt items")
_eval_latency_hist = _meter.create_histogram("aegis_eval_item_latency_ms", description="Item evaluation latency (ms)")


class LabTelemetry:
    """In-process telemetry aggregator synced with OpenTelemetry counters."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: Dict[str, int] = {
            "runs_submitted": 0,
            "runs_completed": 0,
            "runs_failed": 0,
            "runs_recovered": 0,
            "items_evaluated": 0,
            "adapter_retries": 0,
            "circuit_breaks": 0,
        }
        self._latencies_ms: list[float] = []
        self.logger = get_structured_logger("aegis_lab.telemetry")

    def inc(self, key: str, value: int = 1, attributes: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + value
        if key == "runs_completed":
            _eval_runs_counter.add(value, attributes or {})
        elif key == "items_evaluated":
            _eval_items_counter.add(value, attributes or {})

    def record_latency(self, ms: float, attributes: Optional[Dict[str, Any]] = None) -> None:
        val = max(0.0, float(ms))
        with self._lock:
            self._latencies_ms.append(val)
            if len(self._latencies_ms) > 2000:
                self._latencies_ms = self._latencies_ms[-1000:]
        _eval_latency_hist.record(val, attributes or {})

    @contextmanager
    def span(self, name: str, attributes: Optional[Dict[str, Any]] = None) -> Iterator[Dict[str, Any]]:
        t0 = time.perf_counter()
        meta: Dict[str, Any] = {"span": name}
        with _tracer.start_as_current_span(name) as otel_span:
            for k, v in (attributes or {}).items():
                if isinstance(v, (str, bool, int, float)):
                    otel_span.set_attribute(k, v)
            try:
                yield meta
            finally:
                dur = round((time.perf_counter() - t0) * 1000.0, 3)
                meta["duration_ms"] = dur
                otel_span.set_attribute("duration_ms", dur)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            lats = sorted(self._latencies_ms)
            counters = dict(self._counters)
        p50 = lats[len(lats) // 2] if lats else 0.0
        p95 = lats[min(len(lats) - 1, int(0.95 * len(lats)))] if lats else 0.0
        return {
            "service": "aegis-research-lab",
            "otel_enabled": True,
            "counters": counters,
            "latency_ms": {"count": len(lats), "p50": round(p50, 2), "p95": round(p95, 2)},
        }


TELEMETRY = LabTelemetry()
