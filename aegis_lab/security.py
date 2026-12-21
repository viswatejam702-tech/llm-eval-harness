"""
Security, RBAC Authentication, Rate Limiting, Safe Loading & Sandboxed Python Runner
for Aegis Research Lab.
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Tuple

from urllib.parse import urlparse
import ipaddress

ROLES = ("viewer", "evaluator", "researcher", "admin", "owner")
ROLE_RANK = {"viewer": 1, "evaluator": 2, "researcher": 3, "admin": 4, "owner": 5}

_BLOCKED_METADATA_HOSTS = frozenset({
    "169.254.169.254",
    "metadata.google.internal",
    "metadata.internal",
})


def validate_model_endpoint_url(url: str, *, allow_localhost: bool = True) -> Tuple[bool, Optional[str]]:
    """
    SSRF guard for user-supplied custom model endpoints.
    Blocks non-HTTP(S) schemes, cloud metadata services, and link-local addresses.
    """
    raw = (url or "").strip()
    if not raw:
        return False, "Endpoint URL is required."
    try:
        parsed = urlparse(raw)
    except Exception:
        return False, "Invalid URL format."
    if parsed.scheme not in ("http", "https"):
        return False, f"Unsupported scheme '{parsed.scheme}'; only http/https allowed."
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "Missing hostname in endpoint URL."
    if host in _BLOCKED_METADATA_HOSTS:
        return False, f"Blocked cloud metadata host '{host}'."
    if not allow_localhost and host in ("localhost", "127.0.0.1", "::1"):
        return False, "Localhost endpoints are disabled in this environment."
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            return False, f"Blocked reserved IP address '{host}'."
    except ValueError:
        pass
    return True, None

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ActorContext:
    actor_id: str
    role: str
    tenant_id: str
    authenticated: bool


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return sha256_bytes(canonical)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class AuthError(PermissionError):
    """Raised when API key authentication or RBAC authorization fails."""


def _configured_keys() -> Dict[str, Tuple[str, str, Optional[str]]]:
    """
    Resolve configured keys map: token -> (actor_id, role, bound_tenant_id).
    Reads optional AEGIS_API_KEYS_JSON (json map) and AEGIS_API_KEY (admin token).
    """
    out: Dict[str, Tuple[str, str, Optional[str]]] = {}
    single = os.getenv("AEGIS_API_KEY", "").strip()
    if single:
        out[single] = ("env_admin", "admin", None)
    raw_json = os.getenv("AEGIS_API_KEYS_JSON", "").strip()
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                for tok, meta in parsed.items():
                    if isinstance(meta, dict):
                        tid = meta.get("tenant_id")
                        bound_tenant = _sanitize_tenant(str(tid)) if tid and str(tid) != "*" else None
                        out[str(tok)] = (str(meta.get("actor_id", "api_user")), str(meta.get("role", "researcher")), bound_tenant)
                    elif isinstance(meta, str):
                        out[str(tok)] = (meta, "researcher", None)
        except json.JSONDecodeError:
            pass
    return out


def authenticate_request(
    *,
    api_key: Optional[str],
    tenant_header: Optional[str] = None,
    min_role: str = "viewer",
) -> ActorContext:
    """
    Validate caller identity, tenant binding, and RBAC role.
    - When AEGIS_AUTH_REQUIRED=true (or keys are configured),
      every call requires constant-time key verification.
    - If a token carries a bound `tenant_id`, mismatched `X-Tenant-Id` requests are rejected (403).
    """
    auth_required = os.getenv("AEGIS_AUTH_REQUIRED", "false").lower() in ("1", "true", "yes")
    keys = _configured_keys()
    tenant = _sanitize_tenant(tenant_header or "default")

    if keys or auth_required:
        candidate = (api_key or "").strip()
        if candidate.lower().startswith("bearer "):
            candidate = candidate[7:].strip()
        if not candidate:
            raise AuthError("Authentication required: missing API key.")
        matched: Optional[Tuple[str, str, Optional[str]]] = None
        for known_tok, info in keys.items():
            if hmac.compare_digest(candidate, known_tok):
                matched = info
                break
        if matched is None:
            raise AuthError("Invalid API key.")
        actor_id, role, bound_tenant = matched
        if bound_tenant is not None and tenant != bound_tenant:
            raise AuthError(f"Tenant mismatch: API key is scoped to tenant '{bound_tenant}'.")
        if ROLE_RANK.get(role, 0) < ROLE_RANK.get(min_role, 1):
            raise AuthError(f"Insufficient role '{role}'; requires '{min_role}'.")
        return ActorContext(actor_id=actor_id, role=role, tenant_id=tenant, authenticated=True)

    return ActorContext(actor_id="local_researcher", role="researcher", tenant_id=tenant, authenticated=False)


def _sanitize_tenant(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "", (raw or "default").strip())[:64]
    return cleaned or "default"


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int = 120, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._events: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> Tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            if len(self._events) > 2048:
                stale = [k for k, dq in self._events.items() if not dq or dq[-1] < cutoff]
                for k in stale:
                    del self._events[k]
            q = self._events[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False, 0
            q.append(now)
            remaining = max(0, self.max_requests - len(q))
        return True, remaining


def validate_safe_path(user_path: str, allowed_roots: Optional[Iterable[Path]] = None) -> Path:
    """Prevent path traversal outside approved workspace roots."""
    roots = [r.resolve() for r in (allowed_roots or [REPO_ROOT])]
    p = Path(user_path)
    resolved = p.resolve() if p.is_absolute() else (roots[0] / p).resolve()
    for r in roots:
        if resolved == r or r in resolved.parents:
            return resolved
    raise ValueError(f"Unsafe path rejected outside approved roots: {user_path}")


SAFE_HF_ID_RE = re.compile(r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+$")


def validate_hf_model_id(model_id: str) -> str:
    """Validate HuggingFace model identifier before weight loading; disallows URLs/paths."""
    cand = (model_id or "").strip()
    if ".." in cand or cand.startswith("/") or cand.startswith("\\") or "://" in cand:
        raise ValueError(f"Unsafe HuggingFace model identifier rejected: {model_id}")
    if not SAFE_HF_ID_RE.match(cand):
        raise ValueError(f"Expected 'org/model-name' format, got: {model_id}")
    return cand


FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "socket", "shutil", "pathlib", "ctypes", "importlib",
    "urllib", "http", "ftplib", "pickle", "marshal", "pty", "resource",
    "builtins", "tempfile", "platform", "asyncio", "multiprocessing", "sqlite3", "posix", "nt",
}
FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "__import__", "open", "input",
    "getattr", "setattr", "delattr", "vars", "globals", "locals", "breakpoint", "dir",
}


def _ast_safety_scan(code: str) -> List[str]:
    issues: List[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc.msg} (line {exc.lineno})"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in FORBIDDEN_IMPORTS:
                    issues.append(f"Blocked import: {top}")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top in FORBIDDEN_IMPORTS:
                issues.append(f"Blocked from-import: {top}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                issues.append(f"Blocked builtin call: {node.func.id}")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in {"system", "popen", "remove", "unlink"}:
                issues.append(f"Blocked attribute call: {node.func.attr}")
    return issues


def sandbox_run_python(
    candidate_code: str,
    test_harness: str,
    *,
    timeout_s: float = 3.0,
) -> Dict[str, Any]:
    """
    Execute untrusted Python solution + verification assertions inside an isolated subprocess:
      - Pre-flight AST static gate blocks forbidden modules/builtins (subprocess, socket, open, eval).
      - Runs with `python -I` (isolated mode) and stripped environment inside a temporary folder.
      - Strictly bounded wall-clock timeout and stdout/stderr capture.
    """
    violations = _ast_safety_scan(candidate_code)
    if violations:
        return {
            "passed": False,
            "sandbox_blocked": True,
            "violations": violations,
            "stdout": "",
            "stderr": "; ".join(violations),
            "duration_ms": 0.0,
        }

    harness_violations = _ast_safety_scan(test_harness)
    if harness_violations:
        return {
            "passed": False,
            "sandbox_blocked": True,
            "violations": harness_violations,
            "stdout": "",
            "stderr": "; ".join(harness_violations),
            "duration_ms": 0.0,
        }

    script = f"{candidate_code}\n\n# --- Verification Assertions ---\n{test_harness}\nprint('AEGIS_SANDBOX_PASS')\n"
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="aegis_sbx_") as tmpdir:
        script_path = Path(tmpdir) / "solution_check.py"
        script_path.write_text(script, encoding="utf-8")
        clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8"}
        for win_var in ("SYSTEMROOT", "WINDIR", "SystemDrive", "TEMP", "TMP"):
            val = os.environ.get(win_var)
            if val:
                clean_env[win_var] = val
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=max(0.5, min(float(timeout_s), 10.0)),
                check=False,
            )
            dur = round((time.perf_counter() - t0) * 1000.0, 2)
            passed = proc.returncode == 0 and "AEGIS_SANDBOX_PASS" in proc.stdout
            return {
                "passed": passed,
                "sandbox_blocked": False,
                "returncode": proc.returncode,
                "violations": [],
                "stdout": proc.stdout[:4096],
                "stderr": proc.stderr[:4096],
                "duration_ms": dur,
            }
        except subprocess.TimeoutExpired:
            return {
                "passed": False,
                "sandbox_blocked": False,
                "returncode": -1,
                "violations": ["TimeoutExpired"],
                "stdout": "",
                "stderr": f"Execution exceeded timeout ({timeout_s}s)",
                "duration_ms": round(timeout_s * 1000.0, 2),
            }
