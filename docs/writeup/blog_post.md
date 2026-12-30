# Building Agent Harnesses That Make Models Reliable: What I Learned from Aegis and Verified RAG

*By M. Viswa Teja Reddy*

Modern language models are remarkably fluent, yet left alone in a single-turn prompt they fail at surprisingly ordinary tasks: exact multi-step arithmetic, strict JSON schema adherence, grounded citation checks, and multi-hop legal lookup. Over the last iteration of two open-source repositories — **[Aegis Harness](https://github.com/viswatejam702-tech/llm-eval-harness)** and **[Verified RAG](https://github.com/viswatejam702-tech/verified-rag)** — I focused on the infrastructure *around* the model rather than chasing bigger weights.

## 1. The Problem: Naked Prompts Fail Silently

When an application sends a raw user query straight to an LLM and displays the returned text, three failure modes show up immediately:

1. **Tool-free guessing:** A model asked to calculate `(14 * 7) + 23`, look up a config version, or recall a policy threshold guesses from weights instead of executing a deterministic tool.
2. **Unvalidated outputs:** Even with prompting, models emit malformed JSON or invalid arguments that crash downstream pipelines unless errors are fed back into a bounded repair loop.
3. **Unverified claims:** In RAG apps, a plausible sentence can still lack support from the retrieved passages or exceed the context budget with duplicate chunks.

## 2. Architecture: Bounded Agent Loop + Observability

Both repositories separate orchestration, tool execution, safety checks, and run accounting:

```mermaid
flowchart LR
  U["User Task"] --> AP["Agent Loop (max_steps budget)"]
  AP --> LLM["Official SDK (OpenAI / Anthropic / DeepSeek)"]
  LLM --> VAL{"Pydantic Validation"}
  VAL -- "invalid (max 2 repairs)" --> LLM
  VAL -- "valid" --> TOOL["Safe Tools: calculator / doc_search / json_lookup"]
  TOOL --> AP
  AP --> OBS["Run Trace & Cost Estimate (SQLite /runs)"]
```

In **Aegis Harness** (`serving/agent_harness.py`), the loop uses the official `openai` SDK (also targeting DeepSeek via `base_url="https://api.deepseek.com"`) and the official `anthropic` Messages API, while keeping an explicit `local_demo` mode for honest offline testing. Every tool call is strictly validated with Pydantic models before execution — and the `calculator` uses an AST arithmetic evaluator with exponent bounds instead of `eval()`.

```mermaid
flowchart TD
  D["Draft Claims + Corpus"] --> CTX["Context Manager (Dedupe + Sentence Compression + Token Budget)"]
  CTX --> CHK{"Claim Support Check"}
  CHK -- "supported" --> OUT["Structured JSON Answer"]
  CHK -- "unsupported (max 2 iterations)" --> RW["Rewrite Query & Re-Retrieve"]
  RW --> CHK
  CHK -- "still unsupported" --> REM["Drop / Flag Unsupported Claim"]
```

In **Verified RAG**, `verificationLoop.ts` handles token-budget context management (ranking by score, Jaccard deduplication at `>= 0.8`, and query-overlap sentence compression) alongside a max-2-iteration self-correcting verification loop. Claims that still fail support after re-retrieval are marked `removed` instead of being presented as verified facts.

## 3. Legal Research Agent with Planning & Session Memory

To move beyond single-turn Q&A, `verified-rag` adds a planner–executor **Research Agent** (`next-app/app/lib/legalCorpus.ts`) backed by a small starter corpus of public-domain Indian statutory sections with official India Code URLs (`indiacode.nic.in`):

- **Negotiable Instruments Act, 1881:** Sections `138`, `139`, `141`, `142`
- **Consumer Protection Act, 2019:** Sections `2(7)`, `34`, `35`, `41`

The planner decomposes each question into 2–3 sub-questions, calls `lookup_section` and `section_search`, updates session memory (`questions`, `sections_read`, `established_facts`), and attaches an explicit *"Educational demo, not legal advice"* disclaimer.

## 4. Measured Offline Harness Lift Results

From `results/harness_lift.json` in `llm-eval-harness` (36 deterministic checkable tasks: 12 arithmetic, 12 JSON lookup, 12 local doc QA):

| Mode | Passed | Total | Accuracy | Total Latency |
|---|---|---|---|---|
| Offline Baseline (No Tools / No LLM) | 0 | 36 | 0.0% | — |
| Harnessed (Validated Tools: `calc` + `json` + `doc_search`) | **36** | **36** | **100.0%** | **3.28 ms** |

**Important honesty caveat:** This measured run reflects the offline deterministic tool harness with no remote LLM API key attached (`avg_tokens: 0`, `avg_cost_usd: 0.0`). It proves tool execution, Pydantic validation, and automatic graders end to end — **not** that a live small LLM scored 100%. Live small-vs-frontier LLM comparisons require setting `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `DEEPSEEK_API_KEY` and re-running the benchmark.

## 5. Run Cost & Observability

Every traced run records `provider`, `model`, `input_tokens`, `output_tokens`, `total_tokens`, `latency_ms`, `llm_calls`, `tool_calls`, `retries`, `repairs`, and `estimated_cost_usd` derived from a dated pricing table (`PRICING_LAST_UPDATED = "2026-12-30"`). All costs are explicitly labeled as estimates, and Aegis exposes them at `/runs` and `/api/v2/runs/trace`.

## 6. Failures, Bugs Caught & Next Steps

Building this exposed real defects immediately caught by automated tests:
- A greedy regex in Aegis's local demo calculator dropped the leading `(` from `(12 * 8) + 4`, causing an `ast.parse` `SyntaxError` — fixed and covered by `pytest`.
- In Verified RAG, `supabase.ts` previously fell back from `SUPABASE_SERVICE_ROLE_KEY` to `NEXT_PUBLIC_SUPABASE_ANON_KEY` — split into browser-safe `supabasePublic` and fail-closed `supabaseServer`.

Next steps: attach live Groq/Ollama small-model runs to `results/harness_lift.json`, ingest full bare-act text sections from India Code, and connect the neural DeBERTa NLI microservice for entailment checks in production.
