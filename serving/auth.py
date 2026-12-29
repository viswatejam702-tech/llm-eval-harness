"""
Aegis Harness Independent Auth Service (PBKDF2-SHA256 + HMAC-SHA256 + Google GIS)
=================================================================================
Zero hardcoded credentials, zero shared secrets with other projects.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from pydantic import BaseModel, Field

logger = logging.getLogger("aegis.auth")

_AUTH_SECRET = os.getenv("AEGIS_AUTH_SECRET") or secrets.token_urlsafe(32)
_AUTH_SECRET_EPHEMERAL = not bool(os.getenv("AEGIS_AUTH_SECRET"))
_DB_PATH = os.getenv("AEGIS_USERS_DB_PATH") or os.path.join(
    tempfile.gettempdir(), "aegis_users.json"
)
_USERS_MEM: Dict[str, Dict[str, Any]] = {}


class AegisRegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    email: str = Field(..., min_length=5, max_length=128)
    password: str = Field(..., min_length=8, max_length=128)
    organization: Optional[str] = Field(default="Independent Eval Lab", max_length=100)


class AegisLoginRequest(BaseModel):
    account: str = Field(..., min_length=3, max_length=128)
    password: str = Field(..., min_length=6, max_length=128)


def _load_users() -> Dict[str, Dict[str, Any]]:
    if _USERS_MEM:
        return _USERS_MEM
    if os.path.exists(_DB_PATH):
        try:
            with open(_DB_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    _USERS_MEM.update(data)
        except (OSError, json.JSONDecodeError):
            pass
    return _USERS_MEM


def _save_users(users: Dict[str, Dict[str, Any]]) -> None:
    try:
        with open(_DB_PATH, "w", encoding="utf-8") as f:
            json.dump(users, f, indent=2)
    except OSError:
        logger.warning("Aegis users store path is not writable; using in-memory store.")


def _hash_password(password: str, salt_hex: Optional[str] = None) -> Tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return salt.hex(), dk.hex()


def _verify_password(password: str, salt_hex: str, expected_hash: str) -> bool:
    _, computed = _hash_password(password, salt_hex=salt_hex)
    return hmac.compare_digest(computed, expected_hash)


def mint_token(subject: str, role: str, ttl_seconds: int = 86_400) -> str:
    payload = {
        "sub": subject,
        "role": role,
        "iat": int(time.time()),
        "exp": int(time.time()) + ttl_seconds,
        "jti": secrets.token_hex(8),
    }
    body = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).decode("ascii").rstrip("=")
    sig = hmac.new(_AUTH_SECRET.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"aegis.{body}.{sig_b64}"


def register_user(req: AegisRegisterRequest) -> Dict[str, Any]:
    email_key = req.email.strip().lower()
    users = _load_users()
    if email_key in users:
        raise ValueError("DUPLICATE_EMAIL")
    if any(u.get("username", "").lower() == req.username.strip().lower() for u in users.values()):
        raise ValueError("DUPLICATE_USERNAME")
    salt_hex, hash_hex = _hash_password(req.password)
    users[email_key] = {
        "username": req.username.strip(),
        "email": email_key,
        "organization": req.organization or "Independent Eval Lab",
        "role": "researcher",
        "salt": salt_hex,
        "password_hash": hash_hex,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_users(users)
    return {
        "status": "REGISTERED",
        "email": email_key,
        "username": req.username.strip(),
        "role": "researcher",
        "token": mint_token(email_key, "researcher"),
    }


def authenticate_user(req: AegisLoginRequest) -> Optional[Dict[str, Any]]:
    key = req.account.strip().lower()
    users = _load_users()
    rec = users.get(key)
    if not rec:
        for u in users.values():
            if u.get("username", "").lower() == key:
                rec = u
                break
    if not rec or not _verify_password(req.password, rec["salt"], rec["password_hash"]):
        return None
    return {
        "status": "AUTHENTICATED",
        "email": rec["email"],
        "username": rec["username"],
        "role": rec.get("role", "researcher"),
        "token": mint_token(rec["email"], rec.get("role", "researcher")),
        "token_signing": "ephemeral" if _AUTH_SECRET_EPHEMERAL else "configured",
    }


def verify_google_id_token(id_token: str) -> Dict[str, Any]:
    client_id = (os.getenv("AEGIS_GOOGLE_CLIENT_ID") or os.getenv("GOOGLE_CLIENT_ID") or "").strip()
    if not client_id:
        raise RuntimeError("GOOGLE_NOT_CONFIGURED")
    verify_url = f"https://oauth2.googleapis.com/tokeninfo?id_token={urllib.parse.quote(id_token)}"
    with urllib.request.urlopen(verify_url, timeout=8) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    if info.get("aud") != client_id:
        raise PermissionError("AUDIENCE_MISMATCH")
    if info.get("email_verified") not in ("true", True):
        raise PermissionError("EMAIL_NOT_VERIFIED")
    email = info.get("email", "").lower()
    return {
        "status": "AUTHENTICATED",
        "email": email,
        "username": info.get("name") or email.split("@")[0],
        "role": "researcher",
        "provider": "google",
        "token": mint_token(email, "researcher"),
    }
