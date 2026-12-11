"""
Optional Redis Queue Bridge for Aegis Research Lab.

Used only when REDIS_URL is configured (e.g. Docker Compose multi-worker topology).
Falls back cleanly without failing if Redis is omitted in single-node or CI mode.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from aegis_lab.telemetry import TELEMETRY


class RedisJobQueue:
    """Thin optional wrapper over Redis Streams/Lists for worker wakeups."""

    def __init__(self, redis_url: Optional[str] = None, stream_key: str = "aegis:eval_runs"):
        self.redis_url = redis_url if redis_url is not None else os.getenv("REDIS_URL", "")
        self.stream_key = stream_key
        self._client: Any = None

    @property
    def enabled(self) -> bool:
        return bool(self.redis_url.strip())

    def _get_client(self):
        if not self.enabled:
            return None
        if self._client is not None:
            return self._client
        try:
            import redis

            self._client = redis.Redis.from_url(self.redis_url, decode_responses=True, socket_timeout=2.0)
            self._client.ping()
            return self._client
        except Exception as exc:
            TELEMETRY.logger.warning("Redis unavailable (%s); continuing with DB queue polling", exc)
            self._client = None
            return None

    def enqueue(self, run_id: str) -> bool:
        client = self._get_client()
        if client is None:
            return False
        try:
            client.xadd(self.stream_key, {"run_id": run_id})
            return True
        except Exception as exc:
            TELEMETRY.logger.warning("Redis xadd failed: %s", exc)
            return False

    def health_check(self) -> dict[str, object]:
        if not self.enabled:
            return {"enabled": False, "status": "disabled"}
        client = self._get_client()
        if client is None:
            return {"enabled": True, "status": "unreachable"}
        try:
            length = client.xlen(self.stream_key)
            return {"enabled": True, "status": "ok", "stream_length": int(length)}
        except Exception as exc:
            return {"enabled": True, "status": "error", "error": str(exc)}
