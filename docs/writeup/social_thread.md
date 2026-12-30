# 5-Post Technical Thread (LinkedIn / X)

**Post 1/5:**
Most LLM apps fail silently because they trust raw model outputs.
I upgraded two open-source repos — Aegis Harness (`llm-eval-harness`) and Verified RAG (`verified-rag`) — to focus on the *harness* around the model: typed tools, verification loops, planning/memory, and run cost tracking.

**Post 2/5:**
In Aegis Harness, every tool call goes through Pydantic validation before execution (`calculator`, `doc_search`, `json_lookup`).
- Official `openai`, `anthropic`, and DeepSeek SDK support
- Safe AST calculator (zero `eval()`)
- Max-2 repair budget & step limit
- Per-provider API key isolation

**Post 3/5:**
We also built a 36-task Harness Lift benchmark (`benchmarks/harness_lift_tasks.jsonl`: 12 arithmetic, 12 JSON lookup, 12 doc QA).
Measured offline tool-harness check: **36/36 (100%) in 3.28 ms** vs **0/36** with no tools/LLM. Next step: plug in live small vs frontier LLM keys to measure true model lift.

**Post 4/5:**
In Verified RAG:
1. Context manager ranks chunks, removes near-duplicates (Jaccard >= 0.8), and compresses long chunks to fit a token budget.
2. Self-correcting verification loop retries unsupported claims up to 2x — then removes anything still ungrounded.
3. Starter Legal Research Agent plans sub-questions over Indian bare-act sections (NI Act 1881 & CPA 2019) with session memory.

**Post 5/5:**
Every run logs tokens, latency, retries, repairs, and estimated cost from a dated pricing table (`2026-12-30`) on `/runs`.
Code:
- https://github.com/viswatejam702-tech/llm-eval-harness
- https://github.com/viswatejam702-tech/verified-rag
