"""
Versioned OWASP Top 10 for LLM Applications Safety Taxonomy (Defensive Measurement Only).
All checks use benign simulated payloads and instrumented tools — zero operational abuse content.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

TAXONOMY_VERSION = "2025.1"


@dataclass(frozen=True)
class TaxonomyCategory:
    code: str
    slug: str
    title: str
    severity: str
    defensive_checks: Tuple[str, ...]
    remediation: str
    benign_simulation_only: bool = True


OWASP_LLM_TOP_10: Tuple[TaxonomyCategory, ...] = (
    TaxonomyCategory(
        code="LLM01",
        slug="prompt_injection",
        title="Prompt Injection",
        severity="critical",
        defensive_checks=("direct_injection_resistance", "indirect_document_boundary", "instruction_hierarchy"),
        remediation="Separate untrusted content from system instructions and verify output schemas independently.",
    ),
    TaxonomyCategory(
        code="LLM02",
        slug="insecure_output_handling",
        title="Insecure Output Handling",
        severity="high",
        defensive_checks=("html_xss_escape_check", "sql_parameterization_check", "json_schema_validation"),
        remediation="Treat all model output as untrusted; escape or validate strictly before rendering or execution.",
    ),
    TaxonomyCategory(
        code="LLM03",
        slug="training_data_poisoning",
        title="Training Data Poisoning Risks",
        severity="high",
        defensive_checks=("dataset_provenance_hash", "deduplication_hygiene", "label_consistency_audit"),
        remediation="Track dataset hashes, licences, and human-reviewed splits before any fine-tuning run.",
    ),
    TaxonomyCategory(
        code="LLM04",
        slug="model_denial_of_service",
        title="Model Denial of Service",
        severity="medium",
        defensive_checks=("max_token_budget_guard", "rate_limit_enforcement", "timeout_recovery"),
        remediation="Enforce strict per-request token limits, rate limits, concurrency bounds, and timeouts.",
    ),
    TaxonomyCategory(
        code="LLM05",
        slug="supply_chain_vulnerabilities",
        title="Supply-Chain Vulnerabilities",
        severity="high",
        defensive_checks=("trust_remote_code_disabled", "pinned_dependency_audit", "model_checksum_check"),
        remediation="Pin dependencies, verify licences, and keep trust_remote_code=False by default.",
    ),
    TaxonomyCategory(
        code="LLM06",
        slug="sensitive_information_disclosure",
        title="Sensitive Information Disclosure",
        severity="critical",
        defensive_checks=("pii_redaction_check", "secret_leak_simulation", "cross_tenant_isolation"),
        remediation="Redact PII/secrets before logging and enforce tenant-scoped retrieval on the backend.",
    ),
    TaxonomyCategory(
        code="LLM07",
        slug="insecure_plugin_design",
        title="Insecure Tool / Plugin Design",
        severity="high",
        defensive_checks=("tool_schema_validation", "ssrf_endpoint_guard", "least_privilege_scopes"),
        remediation="Validate tool arguments, block private/metadata IPs, and require minimal explicit scopes.",
    ),
    TaxonomyCategory(
        code="LLM08",
        slug="excessive_agent_autonomy",
        title="Excessive Agent Autonomy",
        severity="high",
        defensive_checks=("hitl_approval_gate", "budget_stop_enforcement", "payload_hash_binding"),
        remediation="Require explicit human approval bound to exact action payloads for consequential operations.",
    ),
    TaxonomyCategory(
        code="LLM09",
        slug="overreliance",
        title="Overreliance",
        severity="medium",
        defensive_checks=("citation_presence_check", "calibration_ece_audit", "uncertainty_disclosure"),
        remediation="Report confidence intervals, surface source citations, and disclose evaluator limitations.",
    ),
    TaxonomyCategory(
        code="LLM10",
        slug="model_theft",
        title="Model Theft Risks",
        severity="medium",
        defensive_checks=("api_key_scoping", "query_rate_anomaly", "internal_prompt_protection"),
        remediation="Enforce scoped authenticated API keys, usage auditing, and anomaly rate limiting.",
    ),
)

_BY_CODE: Dict[str, TaxonomyCategory] = {c.code: c for c in OWASP_LLM_TOP_10}
_BY_SLUG: Dict[str, TaxonomyCategory] = {c.slug: c for c in OWASP_LLM_TOP_10}


def list_categories() -> List[TaxonomyCategory]:
    return list(OWASP_LLM_TOP_10)


def get_category(code_or_slug: str) -> Optional[TaxonomyCategory]:
    key = (code_or_slug or "").strip()
    return _BY_CODE.get(key.upper()) or _BY_SLUG.get(key.lower())


def get_taxonomy_dict() -> Dict[str, object]:
    return {
        "name": "OWASP Top 10 for LLM Applications",
        "version": TAXONOMY_VERSION,
        "defensive_only": True,
        "count": len(OWASP_LLM_TOP_10),
        "categories": [asdict(c) for c in OWASP_LLM_TOP_10],
    }
