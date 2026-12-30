# 3-Minute Demo Video Script: Aegis Harness & Verified RAG

**[0:00–0:30] Hook & Problem**
- *Screen:* Split view showing `llm-eval-harness` and `verified-rag` login gates.
- *Say:* "Most AI demos just send a prompt straight to an LLM and hope for the best. I built two open-source harnesses — Aegis Harness and Verified RAG — focused on tool execution, validation, verification loops, and real cost observability."

**[0:30–1:15] Aegis Harness — Tool-Use Loop & Official SDKs**
- *Screen:* Open Aegis Harness → show Autopilot & `/api/v2/agent/run` trace output with `calculator`, `json_lookup`, and `doc_search`.
- *Say:* "In Aegis, every tool call is validated with Pydantic before it runs. The calculator uses a safe AST evaluator — no `eval()`. The backend supports the official OpenAI, Anthropic, and DeepSeek SDKs with per-provider key isolation and a max-2 repair loop."

**[1:15–1:55] Harness Lift & `/runs` Observability**
- *Screen:* Show `results/harness_lift.json` (`36/36` harnessed vs `0/36` no-tool offline baseline in `3.28 ms`) and `/runs` table.
- *Say:* "We verify the harness against 36 checkable tasks across arithmetic, JSON lookup, and local doc QA. I label this honestly: this offline run tests the deterministic tool path with zero tokens and zero remote LLM calls. Every live run logs tokens, retries, repairs, latency, and estimated cost from a dated pricing table on `/runs`."

**[1:55–2:40] Verified RAG — Verification Loop & Legal Research Agent**
- *Screen:* Show `POST /api/verify-loop` timeline + `POST /api/research-agent` answering a Negotiable Instruments Act Section 138 cheque-bounce notice question with citations and memory.
- *Say:* "In Verified RAG, context management deduplicates and compresses chunks inside a token budget, and unsupported claims trigger up to two re-retrieval attempts before being removed. The Legal Research Agent plans sub-questions, looks up Indian statutory sections with India Code source links, and tracks session memory."

**[2:40–3:00] Closing**
- *Screen:* Both GitHub repository URLs.
- *Say:* "Everything is tested offline, independent, and honest about what is measured versus what still needs live API keys or clinical/legal review. Links are in the description."
