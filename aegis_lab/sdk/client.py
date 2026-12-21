"""
AEGIS Python SDK — Programmatic client for Aegis Research Lab.
Supports evaluations, datasets, models, reports, and OWASP safety taxonomy queries.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx


class AegisAPIError(RuntimeError):
    """Raised when the AEGIS API returns a non-success HTTP response."""

    def __init__(self, status_code: int, message: str, body: Any = None):
        super().__init__(f"AEGIS API error ({status_code}): {message}")
        self.status_code = status_code
        self.message = message
        self.body = body


@dataclass
class EvaluationReport:
    data: Dict[str, Any]

    @property
    def id(self) -> Optional[str]:
        return self.data.get("id") or self.data.get("run_id")

    @property
    def status(self) -> str:
        return str(self.data.get("status", "unknown"))

    def export(self, output_path: str | Path) -> Path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.data, indent=2, default=str), encoding="utf-8")
        return target


class _EvaluationsResource:
    def __init__(self, client: "AegisClient"):
        self._client = client

    def create(
        self,
        *,
        project: str,
        dataset: str,
        models: List[str],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EvaluationReport:
        payload: Dict[str, Any] = {
            "project": project,
            "dataset": dataset,
            "models": models,
        }
        if metadata:
            payload["metadata"] = metadata
        return EvaluationReport(self._client._request("POST", "/api/v2/evaluations", json_body=payload))

    def get(self, evaluation_id: str) -> EvaluationReport:
        return EvaluationReport(self._client._request("GET", f"/api/v2/evaluations/{evaluation_id}"))

    def wait(
        self,
        evaluation_id: str,
        *,
        poll_interval_sec: float = 1.0,
        timeout_sec: float = 120.0,
    ) -> EvaluationReport:
        deadline = time.monotonic() + timeout_sec
        terminal = {"completed", "failed", "cancelled", "stopped"}
        while True:
            report = self.get(evaluation_id)
            if report.status.lower() in terminal:
                return report
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Evaluation '{evaluation_id}' did not finish within {timeout_sec}s.")
            time.sleep(poll_interval_sec)


class _DatasetsResource:
    def __init__(self, client: "AegisClient"):
        self._client = client

    def list(self) -> Dict[str, Any]:
        return self._client._request("GET", "/api/v2/datasets")

    def get(self, dataset_id: str) -> Dict[str, Any]:
        return self._client._request("GET", f"/api/v2/datasets/{dataset_id}")


class _ModelsResource:
    def __init__(self, client: "AegisClient"):
        self._client = client

    def list(self) -> Dict[str, Any]:
        return self._client._request("GET", "/api/v2/models")


class _SafetyResource:
    def __init__(self, client: "AegisClient"):
        self._client = client

    def taxonomy(self) -> Dict[str, Any]:
        from aegis_lab.safety.owasp_taxonomy import get_taxonomy_dict

        return get_taxonomy_dict()


class AegisClient:
    """
    HTTP client for AEGIS Evaluation & Red-Team Intelligence Platform.
    Never exposes or logs API credentials.
    """

    def __init__(
        self,
        base_url: str,
        *,
        api_key: Optional[str] = None,
        tenant_id: Optional[str] = None,
        timeout: float = 30.0,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.tenant_id = tenant_id
        self.timeout = timeout

        headers: Dict[str, str] = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if tenant_id:
            headers["X-Tenant-Id"] = tenant_id

        self._http = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
        )
        self.evaluations = _EvaluationsResource(self)
        self.datasets = _DatasetsResource(self)
        self.models = _ModelsResource(self)
        self.safety = _SafetyResource(self)

    def __repr__(self) -> str:
        auth_state = "configured" if self._api_key else "none"
        return f"AegisClient(base_url={self.base_url!r}, auth={auth_state!r}, tenant_id={self.tenant_id!r})"

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        res = self._http.request(method, path, json=json_body, params=params)
        body: Any = None
        if res.content:
            try:
                body = res.json()
            except ValueError:
                body = {"raw": res.text[:400]}
        if res.status_code >= 400:
            msg = body.get("detail") or body.get("error") or res.reason_phrase if isinstance(body, dict) else res.reason_phrase
            raise AegisAPIError(res.status_code, str(msg), body=body)
        return body if isinstance(body, dict) else {"data": body}

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health")

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "AegisClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
