"""
Canonical Multi-Provider Model Registry for Aegis Research Lab & Integrated LLM Arena.
Covers verified official model IDs across generations:
  - OpenAI: GPT-1 -> GPT-2 -> GPT-3 -> GPT-3.5 -> GPT-4/4o/4.5 -> o1/o3/o4 -> GPT-5 -> GPT-6 & GPT-OSS
  - Anthropic: Claude Instant/2 -> Claude 3 -> Claude 3.5/3.7 -> Haiku/Sonnet/Opus 5.5 -> Fable 5.1 & 5.2
  - Google Gemini: Gemini 1.5 -> 2.0 -> 2.5 -> 3.1/3.8 -> Gemini 4 (Hydrogen, Neon, Carbon)
  - Google Gemma: Gemma 1 -> Gemma 2 -> Gemma 3 -> Gemma 4 (E2B, E4B, 12B, 26B-A4B, 31B)
  - DeepSeek, xAI Grok, Mistral AI, Meta Llama 3/4, Alibaba Qwen
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ModelCatalogEntry:
    model_id: str
    display_name: str
    provider: str
    family: str
    generation: str
    adapter_type: str
    released: str
    context_window_k: int
    tier: str  # frontier | reasoning | fast | open_weight | legacy | archival
    lifecycle_status: str  # active | open_weight_hf | legacy | retired_archival
    modalities: List[str] = field(default_factory=lambda: ["text"])
    parameters: str = "Proprietary"
    description: str = ""
    local_cpu_friendly: bool = False
    requires_api_key_env: Optional[str] = None


CANONICAL_MODEL_CATALOG: List[ModelCatalogEntry] = [
    # ─── OpenAI (GPT-1 -> GPT-6 + o-Series + Open Weight) ────────────────────
    ModelCatalogEntry(
        "openai-community/openai-gpt", "GPT-1 (Original 2018)", "OpenAI", "GPT-1", "Gen 1",
        "local_hf", "Jun 2018", 1, "archival", "open_weight_hf", ["text"], "117M",
        "Original Generative Pre-Training Transformer (Radford et al. 2018); open weights hosted on Hugging Face.",
        local_cpu_friendly=True,
    ),
    ModelCatalogEntry(
        "openai-community/gpt2", "GPT-2 (124M Base)", "OpenAI", "GPT-2", "Gen 2",
        "local_hf", "Feb 2019", 1, "open_weight", "open_weight_hf", ["text"], "124M",
        "Open-weight GPT-2 Transformer runnable directly on CPU via LocalHFAdapter.",
        local_cpu_friendly=True,
    ),
    ModelCatalogEntry(
        "sshleifer/tiny-gpt2", "Tiny-GPT2 (CPU Baseline)", "OpenAI / HF", "GPT-2", "Gen 2",
        "local_hf", "2020", 1, "open_weight", "open_weight_hf", ["text"], "100K",
        "Micro GPT-2 test checkpoint used for rapid CPU verification & latency baselines.",
        local_cpu_friendly=True,
    ),
    ModelCatalogEntry(
        "distilbert/distilgpt2", "DistilGPT-2 (82M)", "OpenAI / HF", "GPT-2", "Gen 2",
        "local_hf", "Oct 2019", 1, "open_weight", "open_weight_hf", ["text"], "82M",
        "Distilled open-weight GPT-2 checkpoint runnable on CPU.",
        local_cpu_friendly=True,
    ),
    ModelCatalogEntry(
        "davinci-002", "GPT-3 (davinci-002)", "OpenAI", "GPT-3", "Gen 3",
        "openai", "2020", 16, "legacy", "retired_archival", ["text"], "175B",
        "Historical GPT-3 completions family (sunset/legacy reference ID).",
        requires_api_key_env="OPENAI_API_KEY",
    ),
    ModelCatalogEntry(
        "gpt-3.5-turbo", "GPT-3.5 Turbo", "OpenAI", "GPT-3.5", "Gen 3.5",
        "openai", "Mar 2023", 16, "legacy", "legacy", ["text"], "Undisclosed",
        "Legacy chat-tuned GPT-3.5 tier.",
        requires_api_key_env="OPENAI_API_KEY",
    ),
    ModelCatalogEntry(
        "gpt-4", "GPT-4", "OpenAI", "GPT-4", "Gen 4",
        "openai", "Mar 2023", 8, "legacy", "legacy", ["text"], "Undisclosed",
        "Original GPT-4 multimodal-capable frontier release.",
        requires_api_key_env="OPENAI_API_KEY",
    ),
    ModelCatalogEntry(
        "gpt-4o", "GPT-4o", "OpenAI", "GPT-4o", "Gen 4",
        "openai", "May 2024", 128, "legacy", "active", ["text", "vision", "audio"], "Undisclosed",
        "Omni model unifying text, vision, and audio reasoning.",
        requires_api_key_env="OPENAI_API_KEY",
    ),
    ModelCatalogEntry(
        "gpt-4o-mini", "GPT-4o mini", "OpenAI", "GPT-4o", "Gen 4",
        "openai", "Jul 2024", 128, "fast", "active", ["text", "vision"], "Undisclosed",
        "Compact high-throughput GPT-4o derivative.",
        requires_api_key_env="OPENAI_API_KEY",
    ),
    ModelCatalogEntry(
        "gpt-4.5-preview", "GPT-4.5 Preview", "OpenAI", "GPT-4.5", "Gen 4.5",
        "openai", "Feb 2025", 128, "legacy", "legacy", ["text", "vision"], "Undisclosed",
        "Large unsupervised-scaling bridge generation prior to GPT-5.",
        requires_api_key_env="OPENAI_API_KEY",
    ),
    ModelCatalogEntry(
        "o3", "OpenAI o3", "OpenAI", "o-Series", "Reasoning Gen 3",
        "openai", "Apr 2025", 200, "reasoning", "active", ["text", "vision"], "Undisclosed",
        "Chain-of-thought RL reasoning model with adjustable reasoning_effort.",
        requires_api_key_env="OPENAI_API_KEY",
    ),
    ModelCatalogEntry(
        "o4-mini", "OpenAI o4-mini", "OpenAI", "o-Series", "Reasoning Gen 4",
        "openai", "Apr 2025", 200, "reasoning", "legacy", ["text", "vision"], "Undisclosed",
        "Fast stem/coding RL reasoning model.",
        requires_api_key_env="OPENAI_API_KEY",
    ),
    ModelCatalogEntry(
        "gpt-5.4", "GPT-5.4", "OpenAI", "GPT-5", "Gen 5",
        "openai", "2026", 400, "frontier", "active", ["text", "vision", "tools"], "Undisclosed",
        "Unified GPT-5 flagship generation integrating adaptive chain-of-thought.",
        requires_api_key_env="OPENAI_API_KEY",
    ),
    ModelCatalogEntry(
        "gpt-5.6-sol", "GPT-5.6 Sol", "OpenAI", "GPT-5", "Gen 5",
        "openai", "2026", 400, "frontier", "active", ["text", "vision", "tools"], "Undisclosed",
        "High-reliability balanced GPT-5.6 tier.",
        requires_api_key_env="OPENAI_API_KEY",
    ),
    ModelCatalogEntry(
        "gpt-6-luna", "GPT-6 Luna", "OpenAI", "GPT-6", "Gen 6",
        "openai", "2026", 1000, "fast", "active", ["text", "vision", "audio"], "Undisclosed",
        "High-throughput GPT-6 tier engineered for low-latency agent routing.",
        requires_api_key_env="OPENAI_API_KEY",
    ),
    ModelCatalogEntry(
        "gpt-6.1-terra", "GPT-6.1 Terra", "OpenAI", "GPT-6", "Gen 6",
        "openai", "2026", 1000, "fast", "active", ["text", "vision"], "Undisclosed",
        "Fast visual reasoning and multimodal synthesis model in the GPT-6 series.",
        requires_api_key_env="OPENAI_API_KEY",
    ),
    ModelCatalogEntry(
        "gpt-6.2-sol", "GPT-6.2 Sol", "OpenAI", "GPT-6", "Gen 6",
        "openai", "2026", 1000, "frontier", "active", ["text", "vision", "tools"], "Undisclosed",
        "Balanced frontier intelligence and scale in the GPT-6.2 generation.",
        requires_api_key_env="OPENAI_API_KEY",
    ),
    ModelCatalogEntry(
        "gpt-6.2-astra", "GPT-6.2 Astra", "OpenAI", "GPT-6", "Gen 6",
        "openai", "2026", 1000, "frontier", "active", ["text", "vision", "tools"], "Undisclosed",
        "OpenAI top-tier GPT-6.2 flagship for long-horizon coding & scientific reasoning.",
        requires_api_key_env="OPENAI_API_KEY",
    ),
    ModelCatalogEntry(
        "openai/gpt-oss-20b", "GPT-OSS 20B", "OpenAI", "GPT-OSS", "Open Weight",
        "huggingface", "2026", 128, "open_weight", "open_weight_hf", ["text"], "20B",
        "Open-weight OpenAI reasoning release with inspectable chain-of-thought.",
        requires_api_key_env="HUGGINGFACE_API_KEY",
    ),
    ModelCatalogEntry(
        "openai/gpt-oss-120b", "GPT-OSS 120B", "OpenAI", "GPT-OSS", "Open Weight",
        "huggingface", "2026", 128, "open_weight", "open_weight_hf", ["text"], "120B",
        "Large open-weight OpenAI MoE model.",
        requires_api_key_env="HUGGINGFACE_API_KEY",
    ),

    # ─── Anthropic Claude (Haiku/Sonnet/Opus -> 5.5 -> Fable 5.1 & 5.2) ────────
    ModelCatalogEntry(
        "claude-instant-1.2", "Claude Instant 1.2", "Anthropic", "Claude 1", "Gen 1",
        "anthropic", "Aug 2023", 100, "archival", "retired_archival", ["text"], "Proprietary",
        "Historical Claude Instant release (retired).",
        requires_api_key_env="ANTHROPIC_API_KEY",
    ),
    ModelCatalogEntry(
        "claude-2.1", "Claude 2.1", "Anthropic", "Claude 2", "Gen 2",
        "anthropic", "Nov 2023", 200, "archival", "retired_archival", ["text"], "Proprietary",
        "First 200K context Claude 2 checkpoint (retired).",
        requires_api_key_env="ANTHROPIC_API_KEY",
    ),
    ModelCatalogEntry(
        "claude-3-haiku-20240307", "Claude 3 Haiku", "Anthropic", "Claude 3", "Gen 3",
        "anthropic", "Mar 2024", 200, "fast", "legacy", ["text", "vision"], "Proprietary",
        "Fast, lightweight Claude 3 generation.",
        requires_api_key_env="ANTHROPIC_API_KEY",
    ),
    ModelCatalogEntry(
        "claude-3-opus-20240229", "Claude 3 Opus", "Anthropic", "Claude 3", "Gen 3",
        "anthropic", "Mar 2024", 200, "legacy", "legacy", ["text", "vision"], "Proprietary",
        "Original Claude 3 heavyweight reasoning tier.",
        requires_api_key_env="ANTHROPIC_API_KEY",
    ),
    ModelCatalogEntry(
        "claude-3-5-haiku-20241022", "Claude 3.5 Haiku", "Anthropic", "Claude 3.5", "Gen 3.5",
        "anthropic", "Nov 2024", 200, "fast", "active", ["text"], "Proprietary",
        "Low-latency coding and structured output model.",
        requires_api_key_env="ANTHROPIC_API_KEY",
    ),
    ModelCatalogEntry(
        "claude-3-5-sonnet-20241022", "Claude 3.5 Sonnet", "Anthropic", "Claude 3.5", "Gen 3.5",
        "anthropic", "Oct 2024", 200, "legacy", "active", ["text", "vision", "tools"], "Proprietary",
        "High-accuracy agentic software engineering release.",
        requires_api_key_env="ANTHROPIC_API_KEY",
    ),
    ModelCatalogEntry(
        "claude-3-7-sonnet-20250219", "Claude 3.7 Sonnet", "Anthropic", "Claude 3.7", "Gen 3.7",
        "anthropic", "Feb 2025", 200, "reasoning", "active", ["text", "vision", "tools"], "Proprietary",
        "First Anthropic hybrid extended-thinking reasoning model.",
        requires_api_key_env="ANTHROPIC_API_KEY",
    ),
    ModelCatalogEntry(
        "claude-haiku-5-5", "Claude Haiku 5.5", "Anthropic", "Claude 5.5", "Gen 5.5",
        "anthropic", "2026", 200, "fast", "active", ["text", "vision", "tools"], "Proprietary",
        "Fastest Claude 5.5 model for high-volume routing, verification & classification.",
        requires_api_key_env="ANTHROPIC_API_KEY",
    ),
    ModelCatalogEntry(
        "claude-sonnet-5-5", "Claude Sonnet 5.5", "Anthropic", "Claude 5.5", "Gen 5.5",
        "anthropic", "2026", 1000, "frontier", "active", ["text", "vision", "tools"], "Proprietary",
        "High-speed frontier coding and knowledge work tier in the 5.5 family.",
        requires_api_key_env="ANTHROPIC_API_KEY",
    ),
    ModelCatalogEntry(
        "claude-opus-5-5", "Claude Opus 5.5", "Anthropic", "Claude 5.5", "Gen 5.5",
        "anthropic", "2026", 1000, "frontier", "active", ["text", "vision", "tools"], "Proprietary",
        "Default Anthropic flagship for sustained multi-hour agentic coding & analysis.",
        requires_api_key_env="ANTHROPIC_API_KEY",
    ),
    ModelCatalogEntry(
        "claude-fable-5-1", "Claude Fable 5.1", "Anthropic", "Claude Fable", "Gen 5.1",
        "anthropic", "2026", 1000, "reasoning", "active", ["text", "vision", "tools"], "Proprietary",
        "Fable 5.1 deep-reasoning line for verification-heavy scientific workflows.",
        requires_api_key_env="ANTHROPIC_API_KEY",
    ),
    ModelCatalogEntry(
        "claude-fable-5-2", "Claude Fable 5.2", "Anthropic", "Claude Fable", "Gen 5.2",
        "anthropic", "2026", 1000, "reasoning", "active", ["text", "vision", "tools"], "Proprietary",
        "Anthropic pinnacle reasoning & long-horizon autonomous agent model (Fable 5.2).",
        requires_api_key_env="ANTHROPIC_API_KEY",
    ),

    # ─── Google Gemini (1.5 -> 2.0 -> 2.5 -> 3.1/3.8 -> Gemini 4) ─────────────
    ModelCatalogEntry(
        "gemini-1.5-flash", "Gemini 1.5 Flash", "Google", "Gemini 1.5", "Gen 1.5",
        "gemini", "May 2024", 1000, "legacy", "legacy", ["text", "vision", "audio"], "Proprietary",
        "1M context fast multimodal legacy model.",
        requires_api_key_env="GEMINI_API_KEY",
    ),
    ModelCatalogEntry(
        "gemini-1.5-pro", "Gemini 1.5 Pro", "Google", "Gemini 1.5", "Gen 1.5",
        "gemini", "May 2024", 2000, "legacy", "legacy", ["text", "vision", "audio", "video"], "Proprietary",
        "Long-context 2M multimodal legacy model.",
        requires_api_key_env="GEMINI_API_KEY",
    ),
    ModelCatalogEntry(
        "gemini-2.0-flash", "Gemini 2.0 Flash", "Google", "Gemini 2.0", "Gen 2.0",
        "gemini", "Dec 2024", 1000, "fast", "active", ["text", "vision", "audio", "video"], "Proprietary",
        "Low-latency native multimodal workhorse.",
        requires_api_key_env="GEMINI_API_KEY",
    ),
    ModelCatalogEntry(
        "gemini-2.5-flash", "Gemini 2.5 Flash", "Google", "Gemini 2.5", "Gen 2.5",
        "gemini", "2025", 1000, "fast", "active", ["text", "vision", "audio", "video"], "Proprietary",
        "Hybrid thinking-capable Gemini 2.5 Flash tier.",
        requires_api_key_env="GEMINI_API_KEY",
    ),
    ModelCatalogEntry(
        "gemini-2.5-pro", "Gemini 2.5 Pro", "Google", "Gemini 2.5", "Gen 2.5",
        "gemini", "2025", 1000, "reasoning", "active", ["text", "vision", "audio", "video"], "Proprietary",
        "Deep reasoning Gemini 2.5 Pro flagship.",
        requires_api_key_env="GEMINI_API_KEY",
    ),
    ModelCatalogEntry(
        "gemini-3.1-pro-preview", "Gemini 3.1 Pro", "Google", "Gemini 3", "Gen 3.1",
        "gemini", "2026", 1000, "reasoning", "active", ["text", "vision", "audio", "video"], "Proprietary",
        "1M-context reasoning preview bridging Gemini 2.5 to Gemini 4.",
        requires_api_key_env="GEMINI_API_KEY",
    ),
    ModelCatalogEntry(
        "gemini-3.8-flash", "Gemini 3.8 Flash", "Google", "Gemini 3", "Gen 3.8",
        "gemini", "2026", 1000, "fast", "active", ["text", "vision", "audio"], "Proprietary",
        "High-speed transitional flash model.",
        requires_api_key_env="GEMINI_API_KEY",
    ),
    ModelCatalogEntry(
        "gemini-4-hydrogen", "Gemini 4 Hydrogen", "Google", "Gemini 4", "Gen 4",
        "gemini", "2026", 1000, "fast", "active", ["text", "vision", "audio", "video"], "Proprietary",
        "Ultra-fast everyday Gemini 4 workhorse powering real-time agentic execution.",
        requires_api_key_env="GEMINI_API_KEY",
    ),
    ModelCatalogEntry(
        "gemini-4-neon", "Gemini 4 Neon", "Google", "Gemini 4", "Gen 4",
        "gemini", "2026", 1000, "frontier", "active", ["text", "vision", "audio", "video"], "Proprietary",
        "Code & agent powerhouse featuring configurable low/medium/high/xhigh thinking budgets.",
        requires_api_key_env="GEMINI_API_KEY",
    ),
    ModelCatalogEntry(
        "gemini-4-carbon", "Gemini 4 Carbon", "Google", "Gemini 4", "Gen 4",
        "gemini", "2026", 1000, "frontier", "active", ["text", "vision", "audio", "video"], "Proprietary",
        "Google top-intelligence Gemini 4 frontier model with 1M context and 1M output support.",
        requires_api_key_env="GEMINI_API_KEY",
    ),

    # ─── Google Gemma Open-Weights (Gemma 1 -> Gemma 2 -> Gemma 3 -> Gemma 4) ──
    ModelCatalogEntry(
        "google/gemma-2b-it", "Gemma 1 2B IT", "Google Gemma", "Gemma 1", "Gen 1",
        "huggingface", "Feb 2024", 8, "open_weight", "open_weight_hf", ["text"], "2B",
        "First-generation lightweight open-weights Gemma instruction model.",
        requires_api_key_env="HUGGINGFACE_API_KEY",
    ),
    ModelCatalogEntry(
        "google/gemma-2-9b-it", "Gemma 2 9B IT", "Google Gemma", "Gemma 2", "Gen 2",
        "huggingface", "Jun 2024", 8, "open_weight", "open_weight_hf", ["text"], "9B",
        "Gemma 2 mid-size open-weight instruction checkpoint.",
        requires_api_key_env="HUGGINGFACE_API_KEY",
    ),
    ModelCatalogEntry(
        "google/gemma-3-1b-it", "Gemma 3 1B IT", "Google Gemma", "Gemma 3", "Gen 3",
        "huggingface", "Mar 2025", 32, "open_weight", "open_weight_hf", ["text"], "1B",
        "Compact Gemma 3 1B open-weight model.",
        requires_api_key_env="HUGGINGFACE_API_KEY",
    ),
    ModelCatalogEntry(
        "google/gemma-3-27b-it", "Gemma 3 27B IT", "Google Gemma", "Gemma 3", "Gen 3",
        "huggingface", "Mar 2025", 128, "open_weight", "open_weight_hf", ["text", "vision"], "27B",
        "Single-GPU flagship open multimodal Gemma 3 27B.",
        requires_api_key_env="HUGGINGFACE_API_KEY",
    ),
    ModelCatalogEntry(
        "google/gemma-4-E2B-it", "Gemma 4 E2B IT", "Google Gemma", "Gemma 4", "Gen 4",
        "huggingface", "2026", 128, "open_weight", "open_weight_hf", ["text", "vision", "audio"], "2B Effective",
        "Edge multimodal Gemma 4 E2B model designed for on-device inference.",
        requires_api_key_env="HUGGINGFACE_API_KEY",
    ),
    ModelCatalogEntry(
        "google/gemma-4-E4B-it", "Gemma 4 E4B IT", "Google Gemma", "Gemma 4", "Gen 4",
        "huggingface", "2026", 128, "open_weight", "open_weight_hf", ["text", "vision", "audio"], "4B Effective",
        "Laptop/mobile agentic Gemma 4 E4B model with Apache 2.0 open weights.",
        requires_api_key_env="HUGGINGFACE_API_KEY",
    ),
    ModelCatalogEntry(
        "google/gemma-4-12B-it", "Gemma 4 12B IT", "Google Gemma", "Gemma 4", "Gen 4",
        "huggingface", "2026", 256, "open_weight", "open_weight_hf", ["text", "vision"], "12B",
        "256K-context unified Gemma 4 Transformer with native multi-token prediction.",
        requires_api_key_env="HUGGINGFACE_API_KEY",
    ),
    ModelCatalogEntry(
        "google/gemma-4-26B-A4B-it", "Gemma 4 26B-A4B MoE", "Google Gemma", "Gemma 4", "Gen 4",
        "huggingface", "2026", 256, "open_weight", "open_weight_hf", ["text", "vision"], "26B (4B active)",
        "Sparse MoE Gemma 4 model pairing 26B capacity with 4B active inference cost.",
        requires_api_key_env="HUGGINGFACE_API_KEY",
    ),
    ModelCatalogEntry(
        "google/gemma-4-31B-it", "Gemma 4 31B IT", "Google Gemma", "Gemma 4", "Gen 4",
        "huggingface", "2026", 256, "open_weight", "open_weight_hf", ["text", "vision"], "31B",
        "Dense open-weight flagship of the Apache 2.0 Gemma 4 lineup.",
        requires_api_key_env="HUGGINGFACE_API_KEY",
    ),

    # ─── DeepSeek, xAI Grok, Mistral, Meta Llama, Alibaba Qwen ───────────────
    ModelCatalogEntry(
        "deepseek-chat", "DeepSeek V3 / Chat", "DeepSeek", "DeepSeek", "Gen 3+",
        "deepseek", "Dec 2024", 128, "frontier", "active", ["text"], "671B MoE",
        "DeepSeek standard chat endpoint (V3 / V4 router).",
        requires_api_key_env="DEEPSEEK_API_KEY",
    ),
    ModelCatalogEntry(
        "deepseek-reasoner", "DeepSeek R1 / Reasoner", "DeepSeek", "DeepSeek R", "Reasoning",
        "deepseek", "Jan 2025", 128, "reasoning", "active", ["text"], "671B MoE",
        "RL-trained chain-of-thought reasoning endpoint.",
        requires_api_key_env="DEEPSEEK_API_KEY",
    ),
    ModelCatalogEntry(
        "deepseek-v4-pro", "DeepSeek V4 Pro", "DeepSeek", "DeepSeek V4", "Gen 4",
        "deepseek", "2026", 256, "frontier", "active", ["text", "code"], "MoE",
        "Next-generation DeepSeek flagship coding & math architecture.",
        requires_api_key_env="DEEPSEEK_API_KEY",
    ),
    ModelCatalogEntry(
        "grok-3-mini-latest", "Grok 3 Mini", "xAI", "Grok 3", "Gen 3",
        "xai", "2025", 131, "fast", "active", ["text"], "Proprietary",
        "Fast xAI reasoning-capable mini model.",
        requires_api_key_env="XAI_API_KEY",
    ),
    ModelCatalogEntry(
        "grok-4.20", "Grok 4.20 Reasoning", "xAI", "Grok 4", "Gen 4",
        "xai", "2026", 256, "reasoning", "active", ["text", "vision"], "Proprietary",
        "xAI reasoning-specialized Grok 4.20 endpoint.",
        requires_api_key_env="XAI_API_KEY",
    ),
    ModelCatalogEntry(
        "grok-4.7", "Grok 4.7", "xAI", "Grok 4", "Gen 4",
        "xai", "2026", 256, "frontier", "active", ["text", "vision", "tools"], "Proprietary",
        "xAI flagship Grok 4 release.",
        requires_api_key_env="XAI_API_KEY",
    ),
    ModelCatalogEntry(
        "mistral-small-4", "Mistral Small 4", "Mistral AI", "Mistral 4", "Gen 4",
        "mistral", "2026", 128, "fast", "active", ["text", "vision"], "Proprietary",
        "Fast enterprise latency-optimized Mistral tier.",
        requires_api_key_env="MISTRAL_API_KEY",
    ),
    ModelCatalogEntry(
        "mistral-large-4", "Mistral Large 4", "Mistral AI", "Mistral 4", "Gen 4",
        "mistral", "2026", 256, "frontier", "active", ["text", "vision", "tools"], "Proprietary",
        "Mistral flagship sparse MoE multilingual & coding model.",
        requires_api_key_env="MISTRAL_API_KEY",
    ),
    ModelCatalogEntry(
        "meta-llama/Llama-3.3-70B-Instruct", "Llama 3.3 70B", "Meta", "Llama 3", "Gen 3.3",
        "huggingface", "Dec 2024", 128, "open_weight", "open_weight_hf", ["text"], "70B",
        "Dense open-weights Llama 3.3 70B instruct model.",
        requires_api_key_env="HUGGINGFACE_API_KEY",
    ),
    ModelCatalogEntry(
        "meta-llama/Llama-4-Scout-17B-16E-Instruct", "Llama 4 Scout (17B-16E)", "Meta", "Llama 4", "Gen 4",
        "huggingface", "Apr 2025", 10000, "open_weight", "open_weight_hf", ["text", "vision"], "109B (17B active)",
        "10M-context natively multimodal 16-expert Llama 4 Scout MoE.",
        requires_api_key_env="HUGGINGFACE_API_KEY",
    ),
    ModelCatalogEntry(
        "meta-llama/Llama-4-Maverick-17B-128E-Instruct", "Llama 4 Maverick (17B-128E)", "Meta", "Llama 4", "Gen 4",
        "huggingface", "Apr 2025", 1000, "open_weight", "open_weight_hf", ["text", "vision"], "400B (17B active)",
        "128-expert open-weight flagship Llama 4 Maverick MoE.",
        requires_api_key_env="HUGGINGFACE_API_KEY",
    ),
    ModelCatalogEntry(
        "qwen4-35b-a3b", "Qwen 4 35B-A3B", "Alibaba Qwen", "Qwen 4", "Gen 4",
        "qwen", "2026", 256, "open_weight", "active", ["text", "code"], "35B (3B active)",
        "Compact active-parameter MoE Qwen 4 model.",
        requires_api_key_env="DASHSCOPE_API_KEY",
    ),
    ModelCatalogEntry(
        "qwen4-max", "Qwen 4 Max", "Alibaba Qwen", "Qwen 4", "Gen 4",
        "qwen", "2026", 256, "frontier", "active", ["text", "vision", "tools"], "Proprietary",
        "Alibaba Cloud frontier Qwen 4 Max model.",
        requires_api_key_env="DASHSCOPE_API_KEY",
    ),
]


def get_model_catalog_with_status(extra_keys: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    """Return every catalog model enriched with live execution readiness (never fabricated)."""
    key_bag = {k.upper(): v for k, v in (extra_keys or {}).items() if v}
    rows: List[Dict[str, Any]] = []
    for entry in CANONICAL_MODEL_CATALOG:
        env_var = entry.requires_api_key_env
        has_key = True if not env_var else bool(os.getenv(env_var, "").strip() or key_bag.get(env_var, ""))
        if entry.lifecycle_status == "retired_archival":
            runnable = False
            readiness = "ARCHIVAL_RETIRED"
        elif entry.adapter_type == "local_hf":
            runnable = True
            readiness = "READY_LOCAL_HF"
        elif has_key:
            runnable = True
            readiness = "READY_API_KEY"
        else:
            runnable = False
            readiness = f"NEEDS_{env_var or 'API_KEY'}"

        d = asdict(entry)
        d["runnable_now"] = runnable
        d["readiness"] = readiness
        rows.append(d)
    return rows


def find_catalog_entry(model_id: str) -> Optional[ModelCatalogEntry]:
    target = model_id.strip().lower()
    for entry in CANONICAL_MODEL_CATALOG:
        if entry.model_id.lower() == target:
            return entry
    return None
