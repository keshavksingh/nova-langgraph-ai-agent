"""Output guardrails node — PII redaction."""

import json

from shared.config import Config
from shared.logging_config import setup_logging

from agent_service.utils.guardrails import check_output_guardrails
from agent_service.graph.state import AgentState

log = setup_logging("agent_service.output_guardrails")


def check_output_guardrails_node(state: AgentState) -> dict:
    """PII redaction on output. No-op if GUARDRAILS_ENABLED=false."""
    if not Config.GUARDRAILS_ENABLED:
        return {}

    framed = state.get("framed_response")
    if not framed or "text" not in framed:
        return {}

    sanitized_text, was_modified, redactions = check_output_guardrails(framed["text"])
    if was_modified:
        updated_framed = dict(framed)
        updated_framed["text"] = sanitized_text
        log.warning("output_pii_redacted", redactions=redactions)
        return {
            "framed_response": updated_framed,
            "output_sanitized": True,
            "output_redactions": redactions,
            "events_buffer": [{
                "type": "guardrail_sanitized",
                "payload": json.dumps({"redacted_types": redactions}),
            }],
        }

    return {
        "output_sanitized": False,
        "output_redactions": [],
    }
