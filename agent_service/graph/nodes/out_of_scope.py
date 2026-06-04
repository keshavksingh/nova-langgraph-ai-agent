"""Out-of-scope handler node — redirect low domain relevance queries."""

import json

from shared.config import Config
from shared.logging_config import setup_logging

from agent_service.utils.guardrails import check_output_guardrails
from agent_service.services import grpc_clients
from agent_service.prompts.templates import OUT_OF_SCOPE_MESSAGE
from agent_service.graph.state import AgentState

import protos.memory_service_pb2 as memory_pb2
import protos.recommendation_service_pb2 as rec_pb2

log = setup_logging("agent_service.out_of_scope")


def handle_out_of_scope(state: AgentState) -> dict:
    """Handle queries with low domain relevance by providing a catalog-aware redirect."""
    session_id = state["session_id"]
    customer_id = state["customer_id"]
    query = state["query"]

    answer = OUT_OF_SCOPE_MESSAGE
    events = []

    # Output guardrails
    if Config.GUARDRAILS_ENABLED:
        sanitized_text, was_modified, redactions = check_output_guardrails(answer)
        if was_modified:
            answer = sanitized_text
            events.append({
                "type": "guardrail_sanitized",
                "payload": json.dumps({"redacted_types": redactions}),
            })

    # Stream tokens
    for word in answer.split(" "):
        events.append({"type": "token", "payload": word + " "})

    # Store assistant turn
    try:
        memory_stub = grpc_clients.get_memory_stub()
        memory_stub.AddConversationTurn(memory_pb2.AddTurnRequest(
            session_id=session_id,
            role="assistant",
            content=answer,
            intent="out_of_scope",
            confidence=1.0,
        ), timeout=Config.GRPC_TIMEOUT_MEMORY)
    except Exception as e:
        log.warning("store_assistant_turn_failed", error=str(e))

    # Get follow-up recommendations
    recommendations = []
    try:
        rec_stub = grpc_clients.get_rec_stub()
        rec_response = rec_stub.GetFollowUpRecommendations(
            rec_pb2.FollowUpRecommendationRequest(
                session_id=session_id,
                last_query=query,
                last_response=answer[:500],
                intent="out_of_scope",
                customer_id=customer_id,
            ),
            timeout=Config.GRPC_TIMEOUT_RECOMMENDATION,
        )
        recommendations = list(rec_response.suggestions)
    except Exception as e:
        log.warning("get_recommendations_failed", error=str(e))

    # Response complete
    complete_payload = json.dumps({
        "response": {
            "text": answer,
            "confidence": 0.5,
            "sources": [],
            "reasoning_steps": 0,
            "tools_used": [],
        },
        "recommendations": recommendations,
    })
    events.append({"type": "response_complete", "payload": complete_payload})

    return {
        "framed_response": {"text": answer, "confidence": 0.5, "sources": []},
        "recommendations": recommendations,
        "events_buffer": events,
    }
