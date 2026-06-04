"""Input guardrails node — regex PII + injection detection."""

import json

from shared.config import Config
from shared.logging_config import setup_logging

from agent_service.utils.guardrails import check_input_guardrails
from agent_service.graph.state import AgentState

log = setup_logging("agent_service.input_guardrails")


def check_input_guardrails_node(state: AgentState) -> dict:
    """Run input guardrails on the query. Sets route='blocked' if unsafe."""
    if not Config.GUARDRAILS_ENABLED:
        return {
            "input_guardrail_safe": True,
            "input_guardrail_issues": [],
        }

    query = state["query"]
    is_safe, sanitized_query, issues = check_input_guardrails(query)

    events = []
    if not is_safe:
        events.append({
            "type": "guardrail_blocked",
            "payload": json.dumps({
                "reason": issues[0].get("detail", "Input blocked by safety filter"),
                "type": issues[0].get("type", "unknown"),
            }),
        })
        return {
            "input_guardrail_safe": False,
            "input_guardrail_issues": issues,
            "route": "blocked",
            "events_buffer": events,
        }

    # Log PII warnings but continue processing
    pii_warnings = [i for i in issues if i.get("type") == "pii_warning"]
    if pii_warnings:
        log.warning("pii_detected_in_input", pii_types=pii_warnings[0].get("pii_types", []))

    return {
        "input_guardrail_safe": True,
        "input_guardrail_issues": issues,
        "query": sanitized_query,
    }
