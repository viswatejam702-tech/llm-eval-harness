# Incident Response & Worker Recovery Runbook

## 1. Orphaned / Stuck `RUNNING` Evaluation Jobs
If a worker container is OOM-killed or restarted mid-evaluation:
1. **Automatic recovery:** Healthy workers call `recover_orphaned_runs(db)` on every polling cycle. Any `RUNNING` job whose `lease_expires_at` timestamp has expired is automatically:
   - Re-queued (`status="QUEUED"`, `worker_id=None`) if `attempt_count < 3`.
   - Explicitly transitioned to `status="FAILED"` with error details if `attempt_count >= 3`.
2. **Manual operator trigger:**
   ```bash
   curl -X POST http://127.0.0.1:8000/api/v2/workers/recover -H "X-API-Key: $AEGIS_API_KEY"
   ```
   Or inspect **Live Workers & Audit** in the Research Observatory UI (`Recover Orphaned Jobs` button).

---

## 2. Circuit Breaker Tripped / Upstream Model Failure
When an external provider or local HuggingFace download fails repeatedly:
- `CircuitBreaker` opens after `failure_threshold=3` consecutive errors and fast-fails subsequent prompts for `reset_timeout_s=15.0s` rather than hanging worker threads.
- Items failing due to adapter outages are persisted as `passed=False` with `failure_reason="AdapterError: ..."` and an explicit entry appended to `run.limitations_json`.
- Inspect `Failure Investigation` -> select run -> inspect item-level error logs.

---

## 3. Compromised Tenant API Key or Unwanted Code Sandbox Alert
1. Rotate `AEGIS_API_KEYS_JSON` immediately and restart the `api` service.
2. Query `/api/v2/audit-logs` to enumerate all datasets, experiments, and runs created by the compromised `actor_id`.
3. Verify no forbidden imports slipped past AST checks in `aegis_lab/security.py` (`audit_logs` & container filesystem integrity).
