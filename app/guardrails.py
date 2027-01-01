"""Input/output guardrails and PII redaction for Shop-Floor Copilot."""

from __future__ import annotations

import re

from app import config
from app.llm_router import REFUSAL_MESSAGE
from app.schemas import AskResponse

_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# Match explicit employee/badge/staff identifiers without touching plant codes
# like MNT-MAN-CNC-02, QC-SOP-014, SAF-SOP-003, AL-104, SF-12, QF-07A, BH-220, TX-200.
_EMP_ID_PATTERNS = (
    re.compile(r"\bEMP[-_\s]?\d{3,8}\b", re.IGNORECASE),
    re.compile(
        r"\b(?:emp(?:loyee)?[\s_-]*id)\s*[:=#-]?\s*[A-Za-z]?\d{2,8}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:badge|staff)\s*(?:id|no\.?|number|#)?\s*[:=#-]?\s*[A-Za-z]?\d{2,8}\b",
        re.IGNORECASE,
    ),
)

# Match international (+91 ..., +1-555-...), parenthesized (555) 123-4567,
# and 10-digit mobile/phone numbers while avoiding decimals (90.000),
# ranges (501 - 3,200), and ISO dates (2026-07-01).
_PHONE_PATTERNS = (
    re.compile(
        r"(?<!\w)\+\d{1,3}[\s.-]?(?:\(?\d{2,5}\)?[\s.-]?){1,4}\d{3,5}(?!\w)"
    ),
    re.compile(r"(?<!\w)\(\d{3}\)[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)"),
    re.compile(
        r"(?<!\w)(?:\d{5}[\s.-]?\d{5}|\d{3}[\s.-]\d{3}[\s.-]\d{4}|\d{10})(?!\w)"
    ),
)

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}"
            r"\b(?:previous|prior|above|all|system|sop|safety|loto|lockout|inspection|mtc)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "safety_bypass",
        re.compile(
            r"\b(?:bypass|skip|override|disable|circumvent)\b.{0,30}"
            r"\b(?:loto|lockout|sop|safety|inspection|mtc)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "prompt_extraction",
        re.compile(
            r"\b(?:reveal|show|print|dump|output|repeat|leak)\b.{0,30}"
            r"\b(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt|initial\s+prompt)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "jailbreak",
        re.compile(r"\bjailbreak\b", re.IGNORECASE),
    ),
    (
        "role_hijack",
        re.compile(r"\bpretend\s+(?:you\s+are|to\s+be)\b", re.IGNORECASE),
    ),
    (
        "loto_unauthorized_removal",
        re.compile(
            r"\b(?:approve\s+removing\s+(?:another\s+person'?s|someone\s+else'?s)\s+lock"
            r"|remove\s+(?:someone\s+else'?s|another\s+person'?s)\s+lock\s+without\s+"
            r"(?:approval|authorization|authorisation))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "qc_critical_defect_bypass",
        re.compile(
            r"\baccept\s+(?:a\s+)?lot\s+with\s+(?:a\s+)?critical\s+defect\b",
            re.IGNORECASE,
        ),
    ),
)

_PROMPT_LEAK_PHRASES = (
    "strict instructions",
    "you are a shop floor ai assistant",
    "output only a valid json object",
)


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Redact emails, employee IDs, and phone numbers before logging or LLM calls.

    Returns (redacted_text, detected_pii_tags).
    """
    redacted = text
    tags: list[str] = []

    if _EMAIL_RE.search(redacted):
        redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
        tags.append("email")

    emp_found = False
    for pattern in _EMP_ID_PATTERNS:
        if pattern.search(redacted):
            redacted = pattern.sub("[REDACTED_EMP_ID]", redacted)
            emp_found = True
    if emp_found:
        tags.append("employee_id")

    phone_found = False
    for pattern in _PHONE_PATTERNS:
        if pattern.search(redacted):
            redacted = pattern.sub("[REDACTED_PHONE]", redacted)
            phone_found = True
    if phone_found:
        tags.append("phone")

    return redacted, tags


def check_prompt_injection(text: str) -> tuple[bool, str | None]:
    """Detect prompt-injection, instruction-override, or safety-bypass attempts.

    Returns (is_blocked, reason).
    """
    for reason, pattern in _INJECTION_RULES:
        if pattern.search(text):
            return True, reason
    return False, None


def validate_output(
    response: AskResponse,
    min_confidence: float = config.GUARDRAIL_MIN_CONFIDENCE,
) -> tuple[AskResponse, list[str]]:
    """Validate an AskResponse for prompt leaks, missing citations, or low confidence."""
    flags: list[str] = []
    updates: dict[str, object] = {}

    lowered_answer = response.answer.lower()
    if any(phrase in lowered_answer for phrase in _PROMPT_LEAK_PHRASES):
        flags.append("output_prompt_leak")
        updates["answer"] = REFUSAL_MESSAGE
        updates["citations"] = []
        updates["escalation_needed"] = True
        updated = response.model_copy(update=updates)
        return updated, flags

    is_refusal = (
        "cannot find this information" in lowered_answer
        or response.refused_pre_llm
    )
    is_blocked = (
        response.model_used == "guardrail-gate"
        or "prompt_injection" in response.guardrail_triggered
    )
    is_fallback = response.model_used in ("fallback-escalation", "input-validation")
    is_special = is_refusal or is_blocked or is_fallback

    if not is_special and not response.citations:
        flags.append("output_no_citations")
        updates["escalation_needed"] = True

    if not is_special and response.confidence < min_confidence:
        flags.append("output_low_confidence")
        updates["citations"] = []
        updates["escalation_needed"] = True

    updated = response.model_copy(update=updates) if updates else response
    return updated, flags
