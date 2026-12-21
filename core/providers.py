"""
LLM Provider Adapters — Unified interface for querying any LLM.

Supports: OpenAI, Anthropic, Google Gemini, Ollama (local), HuggingFace Inference,
and any OpenAI-compatible endpoint (vLLM, LM Studio, Together AI, Groq, etc.)
"""

from __future__ import annotations

import logging
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("eval-harness.providers")


# ─── Data Structures ──────────────────────────────────────────────────────────

class ProviderType(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    GROQ = "groq"
    DEEPSEEK = "deepseek"
    XAI = "xai"
    MISTRAL = "mistral"
    QWEN = "qwen"
    OPENROUTER = "openrouter"
    OLLAMA = "ollama"
    HUGGINGFACE = "huggingface"
    OPENAI_COMPATIBLE = "openai_compatible"


@dataclass
class LLMResponse:
    """Standardised response container from any provider."""
    text: str
    model: str
    provider: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def tokens_per_second(self) -> float:
        if self.latency_ms <= 0 or self.completion_tokens <= 0:
            return 0.0
        return (self.completion_tokens / self.latency_ms) * 1000.0


@dataclass
class ProviderConfig:
    """Configuration for a single LLM provider."""
    provider_type: ProviderType
    model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 2048
    top_p: float = 1.0
    timeout_s: float = 120.0
    extra_params: Dict[str, Any] = field(default_factory=dict)

    def display_name(self) -> str:
        return f"{self.provider_type.value}:{self.model}"


# ─── Abstract Base ─────────────────────────────────────────────────────────────

class BaseLLMProvider(ABC):
    """Abstract LLM provider interface."""

    def __init__(self, config: ProviderConfig):
        self.config = config
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            limits = httpx.Limits(max_keepalive_connections=16, max_connections=32)
            self._client = httpx.AsyncClient(timeout=self.config.timeout_s, limits=limits)
        return self._client

    async def close(self):
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs,
    ) -> LLMResponse:
        ...

    @abstractmethod
    async def generate_multi_turn(
        self,
        messages: List[Dict[str, str]],
        **kwargs,
    ) -> LLMResponse:
        ...


# ─── OpenAI Provider ──────────────────────────────────────────────────────────

class OpenAIProvider(BaseLLMProvider):
    """OpenAI API (GPT-4o, GPT-4.1, o3, etc.)"""

    async def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> LLMResponse:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return await self.generate_multi_turn(messages, **kwargs)

    async def generate_multi_turn(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        client = await self._get_client()
        env_key = kwargs.pop("_api_key_override", None)
        api_key = self.config.api_key or (env_key if env_key is not None else os.getenv("OPENAI_API_KEY", ""))
        base_url = (self.config.base_url or "https://api.openai.com/v1").rstrip("/")
        model_name = self.config.model
        is_reasoning = bool(re.match(r"^(o1|o3|o4|gpt-5)", model_name.strip().lower()))

        max_tok = kwargs.get("max_tokens", self.config.max_tokens)
        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            **self.config.extra_params,
        }
        if is_reasoning:
            payload["max_completion_tokens"] = max_tok
        else:
            payload["temperature"] = kwargs.get("temperature", self.config.temperature)
            payload["max_tokens"] = max_tok
            payload["top_p"] = kwargs.get("top_p", self.config.top_p)

        t0 = time.perf_counter()
        try:
            resp = await client.post(
                f"{base_url}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            )
            latency = (time.perf_counter() - t0) * 1000
            resp.raise_for_status()
            data = resp.json()

            choice = data["choices"][0]
            usage = data.get("usage", {})

            return LLMResponse(
                text=choice["message"]["content"],
                model=data.get("model", self.config.model),
                provider="openai",
                latency_ms=latency,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
                finish_reason=choice.get("finish_reason", ""),
                raw=data,
            )
        except Exception as e:
            latency = (time.perf_counter() - t0) * 1000
            logger.error(f"OpenAI call failed: {e}")
            return LLMResponse(
                text="", model=self.config.model, provider="openai",
                latency_ms=latency, error=str(e),
            )


# ─── Anthropic Provider ───────────────────────────────────────────────────────

class AnthropicProvider(BaseLLMProvider):
    """Anthropic API (Claude Opus, Sonnet, Haiku)"""

    async def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> LLMResponse:
        messages = [{"role": "user", "content": prompt}]
        return await self.generate_multi_turn(messages, system_prompt=system_prompt, **kwargs)

    async def generate_multi_turn(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        client = await self._get_client()
        api_key = self.config.api_key or os.getenv("ANTHROPIC_API_KEY", "")
        base_url = self.config.base_url or "https://api.anthropic.com"

        system_prompt = kwargs.pop("system_prompt", None)
        payload: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
            "temperature": kwargs.get("temperature", self.config.temperature),
        }
        if system_prompt:
            payload["system"] = system_prompt

        t0 = time.perf_counter()
        try:
            resp = await client.post(
                f"{base_url}/v1/messages",
                json=payload,
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
            )
            latency = (time.perf_counter() - t0) * 1000
            resp.raise_for_status()
            data = resp.json()

            text_blocks = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
            usage = data.get("usage", {})

            return LLMResponse(
                text="\n".join(text_blocks),
                model=data.get("model", self.config.model),
                provider="anthropic",
                latency_ms=latency,
                prompt_tokens=usage.get("input_tokens", 0),
                completion_tokens=usage.get("output_tokens", 0),
                total_tokens=usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
                finish_reason=data.get("stop_reason", ""),
                raw=data,
            )
        except Exception as e:
            latency = (time.perf_counter() - t0) * 1000
            logger.error(f"Anthropic call failed: {e}")
            return LLMResponse(
                text="", model=self.config.model, provider="anthropic",
                latency_ms=latency, error=str(e),
            )


# ─── Google Gemini Provider ───────────────────────────────────────────────────

class GeminiProvider(BaseLLMProvider):
    """Google Gemini API (gemini-2.5-pro, gemini-2.5-flash, etc.)"""

    async def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> LLMResponse:
        messages = []
        if system_prompt:
            messages.append({"role": "user", "content": system_prompt})
            messages.append({"role": "model", "content": "Understood."})
        messages.append({"role": "user", "content": prompt})
        return await self.generate_multi_turn(messages, **kwargs)

    async def generate_multi_turn(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        client = await self._get_client()
        api_key = self.config.api_key or os.getenv("GEMINI_API_KEY", "")
        model = self.config.model.removeprefix("models/")

        contents = []
        for msg in messages:
            role = "user" if msg["role"] in ("user", "system") else "model"
            contents.append({"role": role, "parts": [{"text": msg["content"]}]})

        payload = {
            "contents": contents,
            "generationConfig": {
                "temperature": kwargs.get("temperature", self.config.temperature),
                "maxOutputTokens": kwargs.get("max_tokens", self.config.max_tokens),
                "topP": kwargs.get("top_p", self.config.top_p),
            },
        }

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, headers=headers, json=payload)
            latency = (time.perf_counter() - t0) * 1000
            resp.raise_for_status()
            data = resp.json()

            candidates = data.get("candidates", [{}])
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "\n".join(p.get("text", "") for p in parts)
            usage = data.get("usageMetadata", {})

            return LLMResponse(
                text=text,
                model=model,
                provider="gemini",
                latency_ms=latency,
                prompt_tokens=usage.get("promptTokenCount", 0),
                completion_tokens=usage.get("candidatesTokenCount", 0),
                total_tokens=usage.get("totalTokenCount", 0),
                finish_reason=candidates[0].get("finishReason", ""),
                raw=data,
            )
        except Exception as e:
            latency = (time.perf_counter() - t0) * 1000
            safe_err = re.sub(r"([?&]key=)[^&\s]+", r"\1[REDACTED]", str(e))
            logger.error(f"Gemini call failed: {safe_err}")
            return LLMResponse(
                text="", model=model, provider="gemini",
                latency_ms=latency, error=safe_err,
            )


# ─── Ollama (Local) Provider ─────────────────────────────────────────────────

class OllamaProvider(BaseLLMProvider):
    """Ollama local models (llama3, mistral, qwen, deepseek, etc.)"""

    async def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> LLMResponse:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return await self.generate_multi_turn(messages, **kwargs)

    async def generate_multi_turn(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        client = await self._get_client()
        base_url = self.config.base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        payload = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", self.config.temperature),
                "num_predict": kwargs.get("max_tokens", self.config.max_tokens),
                "top_p": kwargs.get("top_p", self.config.top_p),
            },
        }

        t0 = time.perf_counter()
        try:
            resp = await client.post(f"{base_url}/api/chat", json=payload)
            latency = (time.perf_counter() - t0) * 1000
            resp.raise_for_status()
            data = resp.json()

            return LLMResponse(
                text=data.get("message", {}).get("content", ""),
                model=data.get("model", self.config.model),
                provider="ollama",
                latency_ms=latency,
                prompt_tokens=data.get("prompt_eval_count", 0),
                completion_tokens=data.get("eval_count", 0),
                total_tokens=data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
                finish_reason=data.get("done_reason", ""),
                raw=data,
            )
        except Exception as e:
            latency = (time.perf_counter() - t0) * 1000
            logger.error(f"Ollama call failed: {e}")
            return LLMResponse(
                text="", model=self.config.model, provider="ollama",
                latency_ms=latency, error=str(e),
            )


# ─── HuggingFace Inference Provider ──────────────────────────────────────────

class HuggingFaceProvider(BaseLLMProvider):
    """HuggingFace Inference API (serverless or dedicated endpoints)"""

    async def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> LLMResponse:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return await self.generate_multi_turn(messages, **kwargs)

    async def generate_multi_turn(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        client = await self._get_client()
        api_key = self.config.api_key or os.getenv("HUGGINGFACE_API_KEY", "")
        base_url = self.config.base_url or "https://api-inference.huggingface.co"
        model = self.config.model

        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
            "temperature": kwargs.get("temperature", self.config.temperature),
            "stream": False,
        }

        t0 = time.perf_counter()
        try:
            resp = await client.post(
                f"{base_url}/models/{model}/v1/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {api_key}"},
            )
            latency = (time.perf_counter() - t0) * 1000
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            usage = data.get("usage", {})

            return LLMResponse(
                text=choice["message"]["content"],
                model=data.get("model", model),
                provider="huggingface",
                latency_ms=latency,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
                finish_reason=choice.get("finish_reason", ""),
                raw=data,
            )
        except Exception as e:
            latency = (time.perf_counter() - t0) * 1000
            logger.error(f"HuggingFace call failed: {e}")
            return LLMResponse(
                text="", model=model, provider="huggingface",
                latency_ms=latency, error=str(e),
            )


# ─── OpenAI-Compatible Provider ──────────────────────────────────────────────

class OpenAICompatibleProvider(OpenAIProvider):
    """Any OpenAI-compatible endpoint (DeepSeek, xAI Grok, Mistral, Qwen, OpenRouter, vLLM, Groq, etc.)."""

    _PRESETS = {
        "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
        "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
        "xai": ("https://api.x.ai/v1", "XAI_API_KEY"),
        "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
        "qwen": ("https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
        "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    }

    async def generate_multi_turn(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        ptype = self.config.provider_type.value
        preset = self._PRESETS.get(ptype)
        resolved_key = self.config.api_key or ""
        if preset:
            default_url, env_key = preset
            if not self.config.base_url:
                self.config.base_url = default_url
            if not resolved_key:
                resolved_key = os.getenv(env_key, "")
        if not resolved_key and ptype != "openai_compatible":
            return LLMResponse(
                text="",
                model=self.config.model,
                provider=ptype,
                latency_ms=0.0,
                error=f"Missing API key for provider '{ptype}'.",
            )
        result = await super().generate_multi_turn(messages, _api_key_override=resolved_key, **kwargs)
        result.provider = ptype
        return result


# ─── Factory ──────────────────────────────────────────────────────────────────

_PROVIDER_MAP = {
    ProviderType.OPENAI: OpenAIProvider,
    ProviderType.ANTHROPIC: AnthropicProvider,
    ProviderType.GEMINI: GeminiProvider,
    ProviderType.GROQ: OpenAICompatibleProvider,
    ProviderType.DEEPSEEK: OpenAICompatibleProvider,
    ProviderType.XAI: OpenAICompatibleProvider,
    ProviderType.MISTRAL: OpenAICompatibleProvider,
    ProviderType.QWEN: OpenAICompatibleProvider,
    ProviderType.OPENROUTER: OpenAICompatibleProvider,
    ProviderType.OLLAMA: OllamaProvider,
    ProviderType.HUGGINGFACE: HuggingFaceProvider,
    ProviderType.OPENAI_COMPATIBLE: OpenAICompatibleProvider,
}


def create_provider(config: ProviderConfig) -> BaseLLMProvider:
    """Factory: instantiate the right provider from a ProviderConfig."""
    cls = _PROVIDER_MAP.get(config.provider_type)
    if cls is None:
        raise ValueError(f"Unknown provider type: {config.provider_type}")
    return cls(config)


def create_provider_from_dict(d: Dict[str, Any]) -> BaseLLMProvider:
    """Create a provider from a plain dict (e.g. loaded from YAML/JSON config)."""
    ptype = ProviderType(d["provider"])
    cfg = ProviderConfig(
        provider_type=ptype,
        model=d["model"],
        api_key=d.get("api_key"),
        base_url=d.get("base_url"),
        temperature=d.get("temperature", 0.0),
        max_tokens=d.get("max_tokens", 2048),
        top_p=d.get("top_p", 1.0),
        timeout_s=d.get("timeout_s", 120.0),
        extra_params=d.get("extra_params", {}),
    )
    return create_provider(cfg)
