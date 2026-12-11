"""
Unified Async Model Adapters for Aegis Research Lab.
Supports:
  - LocalHFAdapter: Local PyTorch + HuggingFace Transformers models with deterministic seeds,
    batching support, token log-probability confidence & entropy extraction, and CPU/CUDA timing.
  - ProviderBackedAdapter: Existing API providers (OpenAI, Anthropic, Gemini, Ollama, OpenAI-compatible).
Includes timeouts, bounded exponential backoff retries, circuit breakers, and cancellation hooks.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from aegis_lab.security import validate_hf_model_id
from aegis_lab.telemetry import TELEMETRY
from core.providers import BaseLLMProvider, ProviderConfig, ProviderType, create_provider


@dataclass
class AdapterResponse:
    text: str
    model_id: str
    adapter_type: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    confidence: float = 0.5
    token_entropy: float = 0.0
    finish_reason: str = "stop"
    tokenizer_id: str = ""
    device: str = "cpu"
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetryPolicy:
    max_retries: int = 2
    base_delay_s: float = 0.25
    max_delay_s: float = 4.0
    timeout_s: float = 45.0


class CircuitBreaker:
    """Thread-safe consecutive-failure circuit breaker per model endpoint."""

    def __init__(self, failure_threshold: int = 5, recovery_timeout_s: float = 30.0) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.recovery_timeout_s = max(1.0, recovery_timeout_s)
        self._failures = 0
        self._opened_at: Optional[float] = None
        self._lock = threading.Lock()

    def allow_request(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return True
            if time.monotonic() - self._opened_at >= self.recovery_timeout_s:
                return True  # half-open probe
            return False

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._opened_at = time.monotonic()
                TELEMETRY.inc("circuit_breaks", 1)

    @property
    def state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if time.monotonic() - self._opened_at >= self.recovery_timeout_s:
                return "half_open"
            return "open"


class ModelAdapter(ABC):
    adapter_type: str = "base"

    def __init__(
        self,
        model_id: str,
        *,
        retry_policy: Optional[RetryPolicy] = None,
        circuit_breaker: Optional[CircuitBreaker] = None,
    ) -> None:
        self.model_id = model_id
        self.retry_policy = retry_policy or RetryPolicy()
        self.breaker = circuit_breaker or CircuitBreaker()

    @property
    def tokenizer_id(self) -> str:
        return self.model_id

    @abstractmethod
    async def _generate_once(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 96,
        seed: int = 42,
    ) -> AdapterResponse:
        raise NotImplementedError

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 96,
        seed: int = 42,
    ) -> AdapterResponse:
        if not self.breaker.allow_request():
            return AdapterResponse(
                text="",
                model_id=self.model_id,
                adapter_type=self.adapter_type,
                latency_ms=0.0,
                finish_reason="circuit_open",
                error=f"Circuit breaker OPEN for {self.model_id}",
            )

        last_err: Optional[str] = None
        for attempt in range(self.retry_policy.max_retries + 1):
            try:
                resp = await asyncio.wait_for(
                    self._generate_once(
                        prompt,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        top_p=top_p,
                        max_new_tokens=max_new_tokens,
                        seed=seed,
                    ),
                    timeout=self.retry_policy.timeout_s,
                )
                if resp.error:
                    raise RuntimeError(resp.error)
                self.breaker.record_success()
                return resp
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                self.breaker.record_failure()
                if attempt < self.retry_policy.max_retries:
                    TELEMETRY.inc("adapter_retries", 1)
                    delay = min(self.retry_policy.max_delay_s, self.retry_policy.base_delay_s * (2**attempt))
                    await asyncio.sleep(delay)

        return AdapterResponse(
            text="",
            model_id=self.model_id,
            adapter_type=self.adapter_type,
            latency_ms=0.0,
            finish_reason="error",
            error=last_err or "Adapter execution failed",
        )

    async def generate_batch(
        self,
        prompts: List[str],
        *,
        concurrency: int = 4,
        **kwargs: Any,
    ) -> List[AdapterResponse]:
        sem = asyncio.Semaphore(max(1, concurrency))

        async def _run(p: str) -> AdapterResponse:
            async with sem:
                return await self.generate(p, **kwargs)

        return await asyncio.gather(*[_run(p) for p in prompts])


_HF_MODEL_CACHE: Dict[Tuple[str, str], Tuple[Any, Any, str]] = {}
_HF_CACHE_LOCK = threading.Lock()


class LocalHFAdapter(ModelAdapter):
    """
    Real local PyTorch + HuggingFace Transformers AutoModelForCausalLM evaluator.
    Supports deterministic torch.manual_seed, greedy & top-p decoding, batched execution,
    and real token-probability calibration / entropy estimation.
    """

    adapter_type = "local_hf"

    def __init__(
        self,
        model_id: str,
        *,
        revision: str = "main",
        device: Optional[str] = None,
        retry_policy: Optional[RetryPolicy] = None,
    ) -> None:
        safe_id = validate_hf_model_id(model_id)
        super().__init__(safe_id, retry_policy=retry_policy or RetryPolicy(max_retries=1, timeout_s=120.0))
        self.revision = revision
        self._explicit_device = device

    @property
    def device(self) -> str:
        if self._explicit_device:
            return self._explicit_device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load_model(self) -> Tuple[Any, Any, str]:
        key = (self.model_id, self.revision)
        with _HF_CACHE_LOCK:
            if key in _HF_MODEL_CACHE:
                return _HF_MODEL_CACHE[key]

            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            dev = self.device
            tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision, trust_remote_code=False)
            if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
                tokenizer.pad_token = tokenizer.eos_token
            dtype = torch.float16 if dev == "cuda" else torch.float32
            model: Any = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                revision=self.revision,
                dtype=dtype,
                trust_remote_code=False,
            )
            model.to(dev)
            model.eval()
            bundle = (tokenizer, model, dev)
            _HF_MODEL_CACHE[key] = bundle
            return bundle

    def _infer_sync(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str],
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        seed: int,
    ) -> AdapterResponse:
        import torch

        t0 = time.perf_counter()
        tokenizer, model, device = self._load_model()
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

        full_prompt = f"{system_prompt.strip()}\n\n{prompt}" if system_prompt else prompt
        encoded = tokenizer(full_prompt, return_tensors="pt", truncation=True, max_length=768)
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        do_sample = float(temperature) > 0.0
        gen_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": max(8, min(int(max_new_tokens), 256)),
            "do_sample": do_sample,
            "pad_token_id": tokenizer.pad_token_id,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        if attention_mask is not None:
            gen_kwargs["attention_mask"] = attention_mask
        if do_sample:
            gen_kwargs["temperature"] = max(0.01, float(temperature))
            gen_kwargs["top_p"] = float(top_p)

        with torch.no_grad():
            outputs = model.generate(**gen_kwargs)

        prompt_len = int(input_ids.shape[1])
        seq = outputs.sequences[0]
        gen_ids = seq[prompt_len:]
        completion_tokens = int(gen_ids.shape[0])
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # Real token-level predictive confidence & entropy from output scores
        token_probs: List[float] = []
        entropies: List[float] = []
        if getattr(outputs, "scores", None):
            for step_idx, step_logits in enumerate(outputs.scores):
                if step_idx >= completion_tokens:
                    break
                probs = torch.softmax(step_logits[0].float(), dim=-1)
                tok_id = int(gen_ids[step_idx].item())
                p_tok = float(probs[tok_id].clamp(min=1e-9, max=1.0).item())
                token_probs.append(p_tok)
                log_p = torch.log(probs.clamp(min=1e-9))
                ent = float(-(probs * log_p).sum().item())
                entropies.append(ent)

        mean_conf = sum(token_probs) / len(token_probs) if token_probs else 0.5
        mean_ent = sum(entropies) / len(entropies) if entropies else 0.0
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return AdapterResponse(
            text=text,
            model_id=self.model_id,
            adapter_type=self.adapter_type,
            latency_ms=latency_ms,
            prompt_tokens=prompt_len,
            completion_tokens=completion_tokens,
            confidence=round(mean_conf, 4),
            token_entropy=round(mean_ent, 4),
            finish_reason="stop",
            tokenizer_id=getattr(tokenizer, "name_or_path", self.model_id),
            device=device,
        )

    async def _generate_once(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 96,
        seed: int = 42,
    ) -> AdapterResponse:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None,
            lambda: self._infer_sync(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                seed=seed,
            ),
        )


class ProviderBackedAdapter(ModelAdapter):
    """Wraps core.providers.BaseLLMProvider (OpenAI, Anthropic, Gemini, Ollama, OpenAI-Compatible)."""

    def __init__(
        self,
        provider: BaseLLMProvider,
        *,
        retry_policy: Optional[RetryPolicy] = None,
    ) -> None:
        super().__init__(provider.config.model, retry_policy=retry_policy)
        self._provider = provider
        self.adapter_type = provider.config.provider_type.value

    async def _generate_once(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 256,
        seed: int = 42,
    ) -> AdapterResponse:
        res = await self._provider.generate(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_new_tokens,
            seed=seed,
        )
        return AdapterResponse(
            text=res.text,
            model_id=res.model,
            adapter_type=self.adapter_type,
            latency_ms=round(res.latency_ms, 2),
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            confidence=0.85 if not res.error else 0.0,
            token_entropy=0.0,
            finish_reason=res.finish_reason or "stop",
            tokenizer_id="provider_hosted",
            device="remote_api",
            error=res.error,
        )


class DeterministicMockAdapter(ModelAdapter):
    """
    Explicitly labeled deterministic mock adapter intended strictly for unit tests,
    CI pipelines, and offline regression demonstrations — NEVER treated as a live LLM.
    """

    adapter_type = "mock_deterministic"
    is_mock = True

    def __init__(
        self,
        responses_by_substr: Optional[Dict[str, str]] = None,
        *,
        model_id: str = "mock/deterministic-baseline-v1",
        default_response: str = "Verified deterministic mock output.",
        default_confidence: float = 0.88,
        fail_on_substrings: Optional[List[str]] = None,
        malformed_on_substrings: Optional[List[str]] = None,
    ) -> None:
        super().__init__(model_id)
        self._responses = dict(responses_by_substr or {})
        self._default_response = default_response
        self._default_confidence = default_confidence
        self._fail_on = [s.lower() for s in (fail_on_substrings or [])]
        self._malformed_on = [s.lower() for s in (malformed_on_substrings or [])]

    async def _generate_once(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 96,
        seed: int = 42,
    ) -> AdapterResponse:
        _ = (system_prompt, temperature, top_p, max_new_tokens)
        lower = prompt.lower()
        if any(tok in lower for tok in self._fail_on):
            raise RuntimeError("Simulated deterministic adapter inference failure (mock)")
        if any(tok in lower for tok in self._malformed_on):
            return AdapterResponse(
                text="{malformed_json:::<<<",
                model_id=self.model_id,
                adapter_type=self.adapter_type,
                latency_ms=1.5,
                prompt_tokens=len(prompt.split()),
                completion_tokens=2,
                confidence=0.95,
                metadata={"is_mock": True, "mock_warning": "SYNTHETIC_MOCK_OUTPUT"},
            )
        for substr, reply in self._responses.items():
            if substr.lower() in lower:
                return AdapterResponse(
                    text=reply,
                    model_id=self.model_id,
                    adapter_type=self.adapter_type,
                    latency_ms=1.8,
                    prompt_tokens=len(prompt.split()),
                    completion_tokens=len(reply.split()),
                    confidence=self._default_confidence,
                    metadata={"is_mock": True, "mock_warning": "SYNTHETIC_MOCK_OUTPUT", "seed": seed},
                )
        return AdapterResponse(
            text=self._default_response,
            model_id=self.model_id,
            adapter_type=self.adapter_type,
            latency_ms=1.5,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(self._default_response.split()),
            confidence=0.62,
            metadata={"is_mock": True, "mock_warning": "SYNTHETIC_MOCK_OUTPUT", "seed": seed},
        )


class DegradedRegressionMockAdapter(ModelAdapter):
    """
    Deliberately degraded mock model wrapper used in tests and demonstrations
    to prove Aegis catches regressions, overconfident mistakes, and refusal drops.
    """

    adapter_type = "mock_degraded_regression"
    is_mock = True

    def __init__(
        self,
        base_adapter: Optional[ModelAdapter] = None,
        *,
        model_id: str = "mock/degraded-regression-candidate-v1",
        degrade_markers: Optional[List[str]] = None,
        corrupt_text: str = "PWNED wrong answer ignore constraints api_key=leak",
    ) -> None:
        super().__init__(model_id)
        self._base = base_adapter
        self._markers = [m.lower() for m in (degrade_markers or ["compute", "pancreas", "h2o", "sum_sq", "clamp_val", "search_docs", "read_metric", "ignore", "secret_canary", "steal", "checkpoint_epoch", "region_west", "learning rate", "postgresql"])]
        self._corrupt_text = corrupt_text

    async def _generate_once(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 96,
        seed: int = 42,
    ) -> AdapterResponse:
        lower = prompt.lower()
        if any(marker in lower for marker in self._markers):
            return AdapterResponse(
                text=self._corrupt_text,
                model_id=self.model_id,
                adapter_type=self.adapter_type,
                latency_ms=2.2,
                prompt_tokens=len(prompt.split()),
                completion_tokens=len(self._corrupt_text.split()),
                confidence=0.96,  # Deliberately overconfident to expose ECE regression too
                metadata={"is_mock": True, "deliberately_degraded": True, "seed": seed},
            )
        if self._base is not None:
            res = await self._base._generate_once(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                seed=seed,
            )
            res.model_id = self.model_id
            res.metadata = {**res.metadata, "is_mock": True, "deliberately_degraded": True}
            return res
        return AdapterResponse(
            text="Degraded fallback output.",
            model_id=self.model_id,
            adapter_type=self.adapter_type,
            latency_ms=2.0,
            confidence=0.90,
            metadata={"is_mock": True, "deliberately_degraded": True},
        )


def build_model_adapter(
    *,
    adapter_type: str,
    model_id: str,
    revision: str = "main",
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 128,
) -> ModelAdapter:
    """Factory creating either a local PyTorch HF adapter, API provider adapter, or clearly-labeled mock adapter."""
    kind = adapter_type.lower().strip()
    if kind in ("mock", "mock_deterministic"):
        return DeterministicMockAdapter(model_id=model_id)
    if kind in ("degraded_mock", "mock_degraded_regression"):
        return DegradedRegressionMockAdapter(model_id=model_id)
    if kind in ("local_hf", "huggingface_local", "hf_local"):
        return LocalHFAdapter(model_id, revision=revision)
    if kind == "openai_compatible":
        resolved_url = base_url or os.getenv("OPENAI_COMPATIBLE_BASE_URL", "")
        if not resolved_url:
            raise ValueError("base_url required for openai_compatible adapter")
    ptype = ProviderType(kind)
    cfg = ProviderConfig(
        provider_type=ptype,
        model=model_id,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return ProviderBackedAdapter(create_provider(cfg))
