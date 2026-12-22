"""Regression tests for provider isolation, Groq registration, and reasoning-model params."""

from __future__ import annotations

import asyncio
import os

from core.providers import ProviderConfig, ProviderType, create_provider


def test_groq_provider_blocks_openai_key_cross_leak(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-leak-to-groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    provider = create_provider(
        ProviderConfig(provider_type=ProviderType.GROQ, model="openai/gpt-oss-20b")
    )
    res = asyncio.run(provider.generate("ping"))
    assert res.provider == "groq"
    assert res.error is not None
    assert "Missing API key" in res.error


def test_deepseek_provider_blocks_openai_key_cross_leak(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-leak-to-deepseek")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    provider = create_provider(
        ProviderConfig(provider_type=ProviderType.DEEPSEEK, model="deepseek-chat")
    )
    res = asyncio.run(provider.generate("ping"))
    assert res.provider == "deepseek"
    assert res.error is not None
    assert "Missing API key" in res.error
