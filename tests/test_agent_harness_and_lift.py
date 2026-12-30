"""Tests for Aegis Agent Harness (mocked SDKs), safe tools, Harness Lift graders, and Observability."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from serving.agent_harness import (
    AgentRunRequest,
    execute_validated_tool,
    run_agent_harness,
    safe_calculate,
)
from serving.harness_lift import grade_answer, load_tasks, run_harness_lift_local
from serving.observability import estimate_cost_usd, list_runs, record_run


def test_safe_calculator_and_validation() -> None:
    assert safe_calculate("(14 * 7) + 23") == 121.0
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        safe_calculate("2 ** 50")

    ok, res = execute_validated_tool("unknown_tool", {})
    assert not ok
    assert "Unknown tool" in str(res)


def test_local_demo_agent_loop_runs_tools() -> None:
    res = run_agent_harness(AgentRunRequest(
        task="Calculate (12 * 8) + 4 and search OWASP prompt injection",
        provider="local_demo",
    ))
    assert res.status == "completed"
    assert res.tool_calls >= 2
    assert "100.0" in res.final_answer


def test_missing_api_key_raises_cleanly() -> None:
    with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
        with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
            run_agent_harness(AgentRunRequest(task="hello", provider="openai", model="gpt-4o-mini"))
    with patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""}, clear=False):
        with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
            run_agent_harness(AgentRunRequest(task="hello", provider="anthropic", model="claude-3-5-haiku-20241022"))


def test_openai_sdk_loop_mocked_with_tool_call() -> None:
    tool_call = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="calculator", arguments='{"expression":"6 * 7"}'),
    )
    msg1 = SimpleNamespace(content=None, tool_calls=[tool_call], model_dump=lambda: {"role": "assistant", "content": ""})
    msg2 = SimpleNamespace(content="The answer is 42.", tool_calls=None, model_dump=lambda: {"role": "assistant", "content": "The answer is 42."})
    resp1 = SimpleNamespace(choices=[SimpleNamespace(message=msg1)], usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10))
    resp2 = SimpleNamespace(choices=[SimpleNamespace(message=msg2)], usage=SimpleNamespace(prompt_tokens=30, completion_tokens=8))

    fake_client = MagicMock()
    fake_client.chat.completions.create.side_effect = [resp1, resp2]

    with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-mock"}, clear=False):
        with patch("openai.OpenAI", return_value=fake_client):
            res = run_agent_harness(AgentRunRequest(task="6*7", provider="openai", model="gpt-4o-mini", max_steps=4))

    assert res.status == "completed"
    assert res.final_answer == "The answer is 42."
    assert res.tool_calls == 1
    assert res.llm_calls == 2
    assert res.total_tokens == 68
    assert res.estimated_cost_usd > 0


def test_harness_lift_tasks_and_runner() -> None:
    tasks = load_tasks()
    assert len(tasks) >= 30
    assert grade_answer({"category": "arithmetic", "expected": "121"}, "121.0")
    report = run_harness_lift_local()
    assert report["task_count"] == len(tasks)
    assert report["summary"][1]["passed"] >= report["summary"][0]["passed"]


def test_observability_cost_and_trace() -> None:
    cost = estimate_cost_usd("gpt-4o-mini", 1_000_000, 1_000_000)
    assert cost == 0.75
    rec = record_run(
        mode="unit_test_mode", provider="openai", model="gpt-4o-mini",
        input_tokens=100, output_tokens=50, latency_ms=12.5, llm_calls=1, tool_calls=0,
    )
    rows = list_runs(limit=5, mode="unit_test_mode")
    assert any(r["run_id"] == rec["run_id"] for r in rows)
