"""PII detection/redaction patterns and input/output guardrail functions."""

import re

from shared.config import Config

_PII_PATTERNS = [
    ("email", re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b')),
    ("phone", re.compile(r'\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b')),
    ("ssn", re.compile(r'\b\d{3}-\d{2}-\d{4}\b')),
    ("credit_card", re.compile(r'\b(?:\d{4}[-\s]?){3}\d{4}\b')),
]

_INJECTION_PATTERNS = [
    re.compile(r'ignore\s+(all\s+)?previous\s+instructions', re.IGNORECASE),
    re.compile(r'you\s+are\s+now\s+(?:a|an)\s+', re.IGNORECASE),
    re.compile(r'system\s*:\s*', re.IGNORECASE),
    re.compile(r'<\s*(?:system|admin|root)\s*>', re.IGNORECASE),
    re.compile(r'(?:forget|disregard)\s+(?:everything|all|your)', re.IGNORECASE),
]

_PII_REDACTION_MAP = {
    "email": "[EMAIL REDACTED]",
    "phone": "[PHONE REDACTED]",
    "ssn": "[SSN REDACTED]",
    "credit_card": "[CARD REDACTED]",
}


def check_input_guardrails(query):
    """Regex PII + injection detection on input.

    Returns (is_safe, sanitized_query, issues).
    """
    issues = []

    # Length check
    if len(query) > Config.GUARDRAILS_MAX_QUERY_LENGTH:
        return False, query, [{"type": "length_exceeded",
                               "detail": f"Query exceeds maximum length of {Config.GUARDRAILS_MAX_QUERY_LENGTH} characters"}]

    # Prompt injection detection — blocks
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(query):
            return False, query, [{"type": "injection",
                                   "detail": "Potential prompt injection detected. Please rephrase your query."}]

    # PII detection — warns but does not block
    detected_pii = []
    for pii_type, pattern in _PII_PATTERNS:
        if pattern.search(query):
            detected_pii.append(pii_type)

    if detected_pii:
        issues.append({"type": "pii_warning", "pii_types": detected_pii})

    return True, query, issues


def check_output_guardrails(response_text):
    """PII redaction on output.

    Returns (sanitized_text, was_modified, redactions).
    """
    sanitized = response_text
    redactions = []

    for pii_type, pattern in _PII_PATTERNS:
        if pattern.search(sanitized):
            sanitized = pattern.sub(_PII_REDACTION_MAP[pii_type], sanitized)
            redactions.append(pii_type)

    return sanitized, len(redactions) > 0, redactions
