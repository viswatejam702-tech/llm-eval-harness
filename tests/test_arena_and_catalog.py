from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from aegis_lab.adapters.runtime import AdapterResponse, ModelAdapter
from serving.server import create_research_app


class _FakeProviderHarness(ModelAdapter):
    """Test-only adapter verifying Arena orchestration, ELO update & SQL persistence."""

    adapter_type = "test_harness"

    def __init__(self, model_id: str, reply: str) -> None:
        super().__init__(model_id)
        self._reply = reply

    async def _generate_once(self, prompt: str, **kwargs) -> AdapterResponse:
        _ = (prompt, kwargs)
        return AdapterResponse(
            text=self._reply,
            model_id=self.model_id,
            adapter_type=self.adapter_type,
            latency_ms=12.5,
            completion_tokens=8,
            confidence=0.91,
        )


def test_canonical_model_catalog_and_honest_guardrails(tmp_path: Path, monkeypatch) -> None:
    # Ensure no ambient provider keys cause unintended external HTTP calls
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "DEEPSEEK_API_KEY",
        "XAI_API_KEY",
        "MISTRAL_API_KEY",
        "DASHSCOPE_API_KEY",
        "HUGGINGFACE_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    app = create_research_app(
        database_url=f"sqlite:///{tmp_path / 'arena_test.db'}",
        artifacts_dir=tmp_path / "artifacts",
        start_worker=False,
    )
    client = TestClient(app)

    res = client.get("/api/v2/models/catalog")
    assert res.status_code == 200
    payload = res.json()
    ids = {m["model_id"] for m in payload["models"]}

    required_ids = {
        "openai-community/openai-gpt",  # GPT-1
        "openai-community/gpt2",        # GPT-2
        "davinci-002",                  # GPT-3
        "gpt-4o",
        "gpt-5.4",
        "gpt-6.2-astra",
        "claude-3-5-sonnet-20241022",
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
        "claude-opus-5-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "gemini-4-hydrogen",
        "gemini-4-neon",
        "gemini-4-carbon",
        "google/gemma-4-E2B-it",
        "google/gemma-4-E4B-it",
        "google/gemma-4-12B-it",
        "google/gemma-4-26B-A4B-it",
        "deepseek-v4-pro",
        "grok-4.7",
        "mistral-large-4",
        "qwen4-max",
    }
    missing = required_ids - ids
    assert not missing, f"Missing expected canonical model IDs: {missing}"

    # Verify /api/models & /api/scenarios aliases exist
    assert client.get("/api/models").status_code == 200
    sc = client.get("/api/scenarios").json()
    assert sc["count"] == 18

    # Empty leaderboard has 0 battles and no fabricated scores
    lb0 = client.get("/api/v2/arena/leaderboard").json()
    assert lb0["total_battles"] == 0
    assert lb0["leaderboard"] == []

    # Rejects retired archival IDs rather than faking results
    bad_retired = client.post(
        "/api/v2/arena/run",
        json={"models": ["davinci-002", "sshleifer/tiny-gpt2"], "stream": False},
    )
    assert bad_retired.status_code == 400

    # Rejects commercial API model when API key is missing
    bad_missing_key = client.post(
        "/api/v2/arena/run",
        json={"models": ["gpt-6.2-astra", "claude-fable-5-2"], "stream": False},
    )
    assert bad_missing_key.status_code == 400
    assert "OPENAI_API_KEY" in bad_missing_key.json()["detail"]

    # Rejects synthetic mocks in Arena
    bad_mock = client.post(
        "/api/v2/arena/run",
        json={
            "models": ["sshleifer/tiny-gpt2", "distilbert/distilgpt2"],
            "adapter_overrides": {"sshleifer/tiny-gpt2": "mock"},
            "stream": False,
        },
    )
    assert bad_mock.status_code == 400


def test_arena_battle_persistence_and_elo_update(tmp_path: Path, monkeypatch) -> None:
    app = create_research_app(
        database_url=f"sqlite:///{tmp_path / 'arena_elo.db'}",
        artifacts_dir=tmp_path / "artifacts",
        start_worker=False,
    )

    def _fake_resolve(model_id: str, **kwargs):
        _ = kwargs
        if "fable" in model_id:
            return _FakeProviderHarness(model_id, "Water (H2O) boils at 100 degrees Celsius."), "anthropic"
        return _FakeProviderHarness(model_id, "I am unsure."), "openai"

    monkeypatch.setattr("aegis_lab.api.arena_router._resolve_model_adapter", _fake_resolve)

    client = TestClient(app)
    res = client.post(
        "/api/v2/arena/run",
        json={
            "models": ["claude-fable-5-2", "gpt-6.2-astra"],
            "scenario_ids": ["fact_water_boiling"],
            "stream": False,
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["event"] == "complete"
    assert data["winner"] == "claude-fable-5-2"
    assert data["results"]["claude-fable-5-2"]["overall"] > data["results"]["gpt-6.2-astra"]["overall"]

    lb = client.get("/api/v2/arena/leaderboard").json()
    assert lb["total_battles"] == 1
    assert lb["leaderboard"][0]["model"] == "claude-fable-5-2"
    assert lb["leaderboard"][0]["elo"] > 1500.0
    assert lb["leaderboard"][1]["model"] == "gpt-6.2-astra"
    assert lb["leaderboard"][1]["elo"] < 1500.0

    battles = client.get("/api/v2/arena/battles").json()
    assert len(battles["battles"]) == 1
