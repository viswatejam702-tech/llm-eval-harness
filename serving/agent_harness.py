"""
Aegis Harness Tool-Use Agent Loop (Official SDKs + Safe Local Tools)
====================================================================
Supports:
- Official `openai` SDK (OpenAI Chat Completions & DeepSeek via base_url="https://api.deepseek.com")
- Official `anthropic` SDK (Messages API with tool use)
- Deterministic local tool-use fallback ONLY when explicitly requested ("local_demo")
  so offline demos & tests run honestly without faking remote API calls.

Safe demo tools (NO arbitrary code execution):
1. calculator(expression) — safe AST arithmetic evaluator (+, -, *, /, //, %, **)
2. doc_search(query) — keyword search over local curated reference docs
3. json_lookup(key) — safe lookup in a small read-only reference JSON dict
"""

from __future__ import annotations

import ast
import json
import operator
import os
import re
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError

from serving.observability import estimate_cost_usd, record_run

# ─── Safe Local Corpus & JSON Lookup ──────────────────────────────────────────

LOCAL_DOCS: List[Dict[str, str]] = [
    {
        "id": "doc_aegis_overview",
        "title": "Aegis Harness Architecture",
        "content": (
            "Aegis Harness evaluates LLMs across factuality, refusal consistency, "
            "indirect prompt injection, demographic bias, paraphrase consistency, "
            "and judge calibration using immutable config hashes and Parquet analytics."
        ),
    },
    {
        "id": "doc_owasp_llm01",
        "title": "OWASP LLM01 Prompt Injection",
        "content": (
            "Prompt injection occurs when untrusted input manipulates an LLM's behavior. "
            "Mitigations include separating system instructions from untrusted data, "
            "strict typed tool schemas, least-privilege tool access, and human approval."
        ),
    },
    {
        "id": "doc_rag_rrf",
        "title": "Reciprocal Rank Fusion (RRF)",
        "content": (
            "RRF merges dense semantic and sparse BM25 rankings using 1 / (k + rank) "
            "with typical k = 60, improving recall robustness without score calibration."
        ),
    },
    {
        "id": "doc_dp_gaussian",
        "title": "Gaussian Mechanism Basics",
        "content": (
            "Differential privacy adds calibrated Gaussian noise proportional to L2 sensitivity. "
            "End-to-end DP requires bounding every data-dependent preprocessing step."
        ),
    },
]

REFERENCE_JSON: Dict[str, Any] = {
    "aegis_version": "3.1",
    "default_rrf_k": 60,
    "max_repair_attempts": 2,
    "owasp_top_risk": "LLM01: Prompt Injection",
    "pricing_currency": "USD",
    "supported_providers": ["openai", "anthropic", "deepseek"],
}

# ─── Safe AST Arithmetic Evaluator ────────────────────────────────────────────

_OPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_calculate(expression: str) -> float:
    """Safely evaluate basic arithmetic via AST (zero eval/exec)."""
    expr = (expression or "").strip()
    if not expr or len(expr) > 120:
        raise ValueError("Expression must be 1..120 characters.")
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return float(_OPS[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 12:
                raise ValueError("Exponent too large (max |12|).")
            return float(_OPS[type(node.op)](left, right))
        raise ValueError(f"Unsupported expression element: {type(node).__name__}")

    result = _eval(tree)
    return round(result, 6)


def tool_doc_search(query: str) -> List[Dict[str, str]]:
    tokens = {t for t in re.findall(r"[a-z0-9]+", (query or "").lower()) if len(t) > 1}
    if not tokens:
        return []
    scored: List[Tuple[int, Dict[str, str]]] = []
    for doc in LOCAL_DOCS:
        hay = (doc["title"] + " " + doc["content"]).lower()
        hits = sum(1 for t in tokens if t in hay)
        if hits > 0:
            scored.append((hits, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scored[:3]]


def tool_json_lookup(key: str) -> Dict[str, Any]:
    k = (key or "").strip()
    if k in REFERENCE_JSON:
        return {"found": True, "key": k, "value": REFERENCE_JSON[k]}
    return {"found": False, "key": k, "available_keys": sorted(REFERENCE_JSON.keys())}


# ─── Pydantic Schemas ─────────────────────────────────────────────────────────

class CalculatorArgs(BaseModel):
    expression: str = Field(..., min_length=1, max_length=120)


class DocSearchArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=200)


class JsonLookupArgs(BaseModel):
    key: str = Field(..., min_length=1, max_length=80)


class ToolCallSchema(BaseModel):
    tool: Literal["calculator", "doc_search", "json_lookup"]
    args: Dict[str, Any]


class AgentStepTrace(BaseModel):
    step: int
    kind: Literal["llm_call", "tool_call", "validation_repair", "final_answer", "error"]
    detail: str
    tool: Optional[str] = None
    args: Optional[Dict[str, Any]] = None
    result: Any = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


class AgentRunRequest(BaseModel):
    task: str = Field(..., min_length=2, max_length=1500)
    provider: Literal["openai", "anthropic", "deepseek", "local_demo"] = "local_demo"
    model: str = Field(default="deterministic-local", max_length=100)
    max_steps: int = Field(default=6, ge=1, le=12)
    max_repairs: int = Field(default=2, ge=0, le=2)


class AgentRunResult(BaseModel):
    run_id: str
    provider: str
    model: str
    task: str
    final_answer: str
    status: Literal["completed", "step_budget_exceeded", "error"]
    steps: List[AgentStepTrace] = Field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    cost_is_estimate: bool = True
    total_latency_ms: float = 0.0
    llm_calls: int = 0
    tool_calls: int = 0
    retries: int = 0
    repairs: int = 0


OPENAI_TOOL_DEFS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Safely evaluate basic arithmetic expressions.",
            "parameters": CalculatorArgs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "doc_search",
            "description": "Search the local Aegis reference documents.",
            "parameters": DocSearchArgs.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "json_lookup",
            "description": "Look up a key in the read-only reference configuration JSON.",
            "parameters": JsonLookupArgs.model_json_schema(),
        },
    },
]

ANTHROPIC_TOOL_DEFS = [
    {
        "name": t["function"]["name"],
        "description": t["function"]["description"],
        "input_schema": t["function"]["parameters"],
    }
    for t in OPENAI_TOOL_DEFS
]


def execute_validated_tool(name: str, raw_args: Dict[str, Any]) -> Tuple[bool, Any]:
    """Validate arguments against Pydantic schema and run safe tool."""
    try:
        if name == "calculator":
            args = CalculatorArgs(**raw_args)
            return True, {"expression": args.expression, "value": safe_calculate(args.expression)}
        if name == "doc_search":
            args = DocSearchArgs(**raw_args)
            return True, {"query": args.query, "matches": tool_doc_search(args.query)}
        if name == "json_lookup":
            args = JsonLookupArgs(**raw_args)
            return True, tool_json_lookup(args.key)
        return False, f"Unknown tool '{name}'. Allowed: calculator, doc_search, json_lookup."
    except (ValidationError, ValueError) as exc:
        return False, f"Validation error: {exc}"


def _run_local_demo(req: AgentRunRequest) -> AgentRunResult:
    """Honest deterministic local tool-calling demo (no fake remote LLM claims)."""
    t0 = time.perf_counter()
    steps: List[AgentStepTrace] = []
    tool_calls = 0
    repairs = 0
    task_l = req.task.lower()
    outputs: List[str] = []

    math_match = re.search(r"([\d\(][\d\s\+\-\*/\(\)\.%]*[\d\)])", req.task)
    if math_match and any(op in math_match.group(1) for op in "+-*/%"):
        expr = math_match.group(1).strip()
        ts = time.perf_counter()
        ok, res = execute_validated_tool("calculator", {"expression": expr})
        tool_calls += 1
        steps.append(AgentStepTrace(
            step=len(steps) + 1,
            kind="tool_call",
            detail=f"Executed calculator on '{expr}'",
            tool="calculator",
            args={"expression": expr},
            result=res,
            latency_ms=round((time.perf_counter() - ts) * 1000.0, 2),
        ))
        if ok:
            outputs.append(f"Calculator: {expr} = {res['value']}")
        else:
            outputs.append(f"Calculator error: {res}")

    if any(k in task_l for k in ("lookup", "key", "rrf", "version", "owasp_top_risk", "json")):
        key = "default_rrf_k" if "rrf" in task_l else ("owasp_top_risk" if "owasp" in task_l else "aegis_version")
        ts = time.perf_counter()
        ok, res = execute_validated_tool("json_lookup", {"key": key})
        tool_calls += 1
        steps.append(AgentStepTrace(
            step=len(steps) + 1,
            kind="tool_call",
            detail=f"Looked up JSON key '{key}'",
            tool="json_lookup",
            args={"key": key},
            result=res,
            latency_ms=round((time.perf_counter() - ts) * 1000.0, 2),
        ))
        if ok and res.get("found"):
            outputs.append(f"JSON Lookup ({key}): {res['value']}")

    if any(k in task_l for k in ("search", "doc", "owasp", "prompt injection", "aegis", "gaussian", "rrf")):
        ts = time.perf_counter()
        ok, res = execute_validated_tool("doc_search", {"query": req.task})
        tool_calls += 1
        steps.append(AgentStepTrace(
            step=len(steps) + 1,
            kind="tool_call",
            detail="Searched local reference documents",
            tool="doc_search",
            args={"query": req.task},
            result=res,
            latency_ms=round((time.perf_counter() - ts) * 1000.0, 2),
        ))
        if ok and res["matches"]:
            m = res["matches"][0]
            outputs.append(f"Doc [{m['id']}] {m['title']}: {m['content']}")

    final_answer = (
        "\n".join(outputs)
        if outputs
        else "Local deterministic tool runner found no matching calculator/doc/json tool pattern. Switch provider to OpenAI, Anthropic, or DeepSeek (with API key set) for open-ended reasoning."
    )
    steps.append(AgentStepTrace(
        step=len(steps) + 1,
        kind="final_answer",
        detail="Compiled final answer from validated tool outputs (deterministic-local mode).",
        result=final_answer,
    ))
    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
    run_meta = record_run(
        mode="agent_harness",
        provider="local_demo",
        model="deterministic-local",
        input_tokens=0,
        output_tokens=0,
        latency_ms=elapsed,
        llm_calls=0,
        tool_calls=tool_calls,
        repairs=repairs,
        status="completed",
        payload={"task": req.task, "final_answer": final_answer},
    )
    return AgentRunResult(
        run_id=run_meta["run_id"],
        provider="local_demo",
        model="deterministic-local",
        task=req.task,
        final_answer=final_answer,
        status="completed",
        steps=steps,
        total_latency_ms=elapsed,
        llm_calls=0,
        tool_calls=tool_calls,
        repairs=repairs,
    )


def run_agent_harness(req: AgentRunRequest) -> AgentRunResult:
    """Execute the provider-agnostic tool-use loop with official SDKs."""
    if req.provider == "local_demo":
        return _run_local_demo(req)

    t0 = time.perf_counter()
    steps: List[AgentStepTrace] = []
    in_tok = 0
    out_tok = 0
    llm_calls = 0
    tool_calls = 0
    repairs = 0
    retries = 0

    if req.provider in ("openai", "deepseek"):
        key_env = "OPENAI_API_KEY" if req.provider == "openai" else "DEEPSEEK_API_KEY"
        api_key = os.getenv(key_env, "").strip()
        if not api_key:
            raise RuntimeError(f"Missing {key_env} environment variable for provider '{req.provider}'.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Official 'openai' package is not installed.") from exc
        client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com" if req.provider == "deepseek" else None)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": "You are Aegis Agent Harness. Use the provided tools when helpful and give concise verified answers."},
            {"role": "user", "content": req.task},
        ]
        for step_idx in range(1, req.max_steps + 1):
            ts = time.perf_counter()
            resp = client.chat.completions.create(
                model=req.model,
                messages=messages,
                tools=OPENAI_TOOL_DEFS,
                temperature=0.0,
            )
            llm_calls += 1
            msg = resp.choices[0].message
            usage = getattr(resp, "usage", None)
            s_in = int(getattr(usage, "prompt_tokens", 0) or 0)
            s_out = int(getattr(usage, "completion_tokens", 0) or 0)
            in_tok += s_in
            out_tok += s_out
            steps.append(AgentStepTrace(
                step=step_idx,
                kind="llm_call",
                detail=f"{req.provider}/{req.model} response",
                latency_ms=round((time.perf_counter() - ts) * 1000.0, 2),
                input_tokens=s_in,
                output_tokens=s_out,
            ))
            if not getattr(msg, "tool_calls", None):
                final = (msg.content or "").strip()
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                meta = record_run(
                    mode="agent_harness", provider=req.provider, model=req.model,
                    input_tokens=in_tok, output_tokens=out_tok, latency_ms=elapsed,
                    llm_calls=llm_calls, tool_calls=tool_calls, retries=retries, repairs=repairs,
                    status="completed", payload={"task": req.task, "final_answer": final},
                )
                return AgentRunResult(
                    run_id=meta["run_id"], provider=req.provider, model=req.model, task=req.task,
                    final_answer=final, status="completed", steps=steps,
                    total_input_tokens=in_tok, total_output_tokens=out_tok, total_tokens=in_tok + out_tok,
                    estimated_cost_usd=estimate_cost_usd(req.model, in_tok, out_tok),
                    total_latency_ms=elapsed, llm_calls=llm_calls, tool_calls=tool_calls,
                    retries=retries, repairs=repairs,
                )
            messages.append(msg.model_dump())
            for tc in msg.tool_calls:
                tname = tc.function.name
                try:
                    raw_args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError as exc:
                    raw_args = {}
                    repairs += 1
                    ok, res = False, f"Malformed tool JSON arguments: {exc}"
                else:
                    ok, res = execute_validated_tool(tname, raw_args)
                    if not ok:
                        repairs += 1
                tool_calls += 1
                steps.append(AgentStepTrace(
                    step=step_idx,
                    kind="tool_call" if ok else "validation_repair",
                    detail=f"Tool {tname} ({'ok' if ok else 'repair sent'})",
                    tool=tname, args=raw_args, result=res,
                ))
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(res)})

    elif req.provider == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Missing ANTHROPIC_API_KEY environment variable for provider 'anthropic'.")
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError("Official 'anthropic' package is not installed.") from exc
        client = anthropic.Anthropic(api_key=api_key)
        messages = [{"role": "user", "content": req.task}]
        for step_idx in range(1, req.max_steps + 1):
            ts = time.perf_counter()
            resp = client.messages.create(
                model=req.model,
                max_tokens=1024,
                tools=ANTHROPIC_TOOL_DEFS,
                messages=messages,
            )
            llm_calls += 1
            usage = getattr(resp, "usage", None)
            s_in = int(getattr(usage, "input_tokens", 0) or 0)
            s_out = int(getattr(usage, "output_tokens", 0) or 0)
            in_tok += s_in
            out_tok += s_out
            steps.append(AgentStepTrace(
                step=step_idx, kind="llm_call", detail=f"anthropic/{req.model} response",
                latency_ms=round((time.perf_counter() - ts) * 1000.0, 2),
                input_tokens=s_in, output_tokens=s_out,
            ))
            tool_uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
            if not tool_uses:
                final = "\n".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text").strip()
                elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                meta = record_run(
                    mode="agent_harness", provider="anthropic", model=req.model,
                    input_tokens=in_tok, output_tokens=out_tok, latency_ms=elapsed,
                    llm_calls=llm_calls, tool_calls=tool_calls, retries=retries, repairs=repairs,
                    status="completed", payload={"task": req.task, "final_answer": final},
                )
                return AgentRunResult(
                    run_id=meta["run_id"], provider="anthropic", model=req.model, task=req.task,
                    final_answer=final, status="completed", steps=steps,
                    total_input_tokens=in_tok, total_output_tokens=out_tok, total_tokens=in_tok + out_tok,
                    estimated_cost_usd=estimate_cost_usd(req.model, in_tok, out_tok),
                    total_latency_ms=elapsed, llm_calls=llm_calls, tool_calls=tool_calls,
                    retries=retries, repairs=repairs,
                )
            messages.append({"role": "assistant", "content": resp.content})
            tool_results = []
            for tu in tool_uses:
                ok, res = execute_validated_tool(tu.name, tu.input if isinstance(tu.input, dict) else {})
                if not ok:
                    repairs += 1
                tool_calls += 1
                steps.append(AgentStepTrace(
                    step=step_idx,
                    kind="tool_call" if ok else "validation_repair",
                    detail=f"Tool {tu.name} ({'ok' if ok else 'repair sent'})",
                    tool=tu.name, args=tu.input if isinstance(tu.input, dict) else {}, result=res,
                ))
                tool_results.append({"type": "tool_result", "tool_use_id": tu.id, "content": json.dumps(res)})
            messages.append({"role": "user", "content": tool_results})

    elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
    meta = record_run(
        mode="agent_harness", provider=req.provider, model=req.model,
        input_tokens=in_tok, output_tokens=out_tok, latency_ms=elapsed,
        llm_calls=llm_calls, tool_calls=tool_calls, retries=retries, repairs=repairs,
        status="step_budget_exceeded",
    )
    return AgentRunResult(
        run_id=meta["run_id"], provider=req.provider, model=req.model, task=req.task,
        final_answer="Step budget exceeded before reaching a final answer.",
        status="step_budget_exceeded", steps=steps,
        total_input_tokens=in_tok, total_output_tokens=out_tok, total_tokens=in_tok + out_tok,
        estimated_cost_usd=estimate_cost_usd(req.model, in_tok, out_tok),
        total_latency_ms=elapsed, llm_calls=llm_calls, tool_calls=tool_calls,
        retries=retries, repairs=repairs,
    )
