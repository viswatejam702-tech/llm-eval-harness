from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from aegis_lab.safety import TAXONOMY_VERSION, get_category, get_taxonomy_dict, list_categories
from aegis_lab.sdk import AegisAPIError, AegisClient
from aegis_lab.security import ROLE_RANK, ROLES, validate_model_endpoint_url


def test_five_role_rbac_and_ssrf_guard():
    assert ROLES == ("viewer", "evaluator", "researcher", "admin", "owner")
    assert ROLE_RANK["viewer"] < ROLE_RANK["evaluator"] < ROLE_RANK["researcher"] < ROLE_RANK["admin"] < ROLE_RANK["owner"]

    ok, err = validate_model_endpoint_url("https://api.openai.com/v1")
    assert ok is True and err is None

    ok_local, _ = validate_model_endpoint_url("http://127.0.0.1:11434/v1", allow_localhost=True)
    assert ok_local is True

    bad_local, _ = validate_model_endpoint_url("http://127.0.0.1:11434/v1", allow_localhost=False)
    assert bad_local is False

    bad_meta, _ = validate_model_endpoint_url("http://169.254.169.254/latest/meta-data/")
    assert bad_meta is False

    bad_scheme, _ = validate_model_endpoint_url("file:///etc/passwd")
    assert bad_scheme is False


def test_live_safety_taxonomy_api_route():
    from fastapi.testclient import TestClient
    from serving.server import app

    client = TestClient(app)
    res = client.get("/api/v2/safety/taxonomy")
    assert res.status_code == 200
    body = res.json()
    assert body["version"] == TAXONOMY_VERSION
    assert body["count"] == 10

    detail = client.get("/api/v2/safety/taxonomy/LLM01")
    assert detail.status_code == 200
    assert detail.json()["category"]["slug"] == "prompt_injection"

    missing = client.get("/api/v2/safety/taxonomy/LLM99")
    assert missing.status_code == 404


def test_owasp_taxonomy_completeness():
    cats = list_categories()
    assert len(cats) == 10
    codes = {c.code for c in cats}
    assert codes == {f"LLM{i:02d}" for i in range(1, 11)}
    assert all(c.benign_simulation_only is True for c in cats)
    assert all(len(c.defensive_checks) >= 2 for c in cats)

    inj = get_category("LLM01")
    assert inj is not None and inj.slug == "prompt_injection"
    assert get_category("excessive_agent_autonomy") is not None

    payload = get_taxonomy_dict()
    assert payload["version"] == TAXONOMY_VERSION
    assert payload["defensive_only"] is True
    assert payload["count"] == 10


def test_sdk_redacts_api_key_in_repr():
    client = AegisClient("https://aegis.local", api_key="secret_token_do_not_leak", tenant_id="lab_a")
    try:
        text = repr(client)
        assert "secret_token_do_not_leak" not in text
        assert "auth='configured'" in text
        assert "tenant_id='lab_a'" in text
    finally:
        client.close()


def test_sdk_create_wait_export_and_auth_headers(tmp_path: Path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path, request.headers.get("authorization"), request.headers.get("x-tenant-id")))
        if request.method == "POST" and request.url.path == "/api/v2/evaluations":
            return httpx.Response(201, json={"id": "eval_42", "status": "queued"})
        if request.method == "GET" and request.url.path == "/api/v2/evaluations/eval_42":
            status = "running" if len(calls) == 2 else "completed"
            return httpx.Response(200, json={"id": "eval_42", "status": status, "score": 0.91})
        if request.method == "GET" and request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        return httpx.Response(404, json={"detail": "Not found"})

    transport = httpx.MockTransport(handler)
    with AegisClient("https://aegis.local", api_key="tok_test", tenant_id="tenant_1", transport=transport) as client:
        assert client.health()["status"] == "healthy"
        created = client.evaluations.create(project="safety-bench", dataset="v1", models=["m-a", "m-b"])
        assert created.id == "eval_42"
        done = client.evaluations.wait("eval_42", poll_interval_sec=0.01, timeout_sec=2.0)
        assert done.status == "completed"
        out_file = done.export(tmp_path / "report.json")
        saved = json.loads(out_file.read_text(encoding="utf-8"))
        assert saved["score"] == 0.91
        assert client.safety.taxonomy()["count"] == 10

    assert all(auth == "Bearer tok_test" and tid == "tenant_1" for _, _, auth, tid in calls)


def test_sdk_raises_structured_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"detail": "Tenant mismatch"})

    with AegisClient("https://aegis.local", api_key="tok_bad", transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(AegisAPIError) as exc:
            client.datasets.list()
        assert exc.value.status_code == 403
        assert "Tenant mismatch" in exc.value.message
