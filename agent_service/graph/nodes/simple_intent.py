"""Simple intent handler node — handle general_question without tools."""

import json

from shared.config import Config
from shared.logging_config import setup_logging

from agent_service.utils.guardrails import check_output_guardrails
from agent_service.services import grpc_clients
from agent_service.services.llm_client import generate_simple_response
from agent_service.prompts.templates import OUT_OF_SCOPE_MESSAGE
from agent_service.graph.state import AgentState

import protos.memory_service_pb2 as memory_pb2
import protos.recommendation_service_pb2 as rec_pb2

log = setup_logging("agent_service.simple_intent")


def handle_simple_intent(state: AgentState) -> dict:
    """Handle intents that don't require tool use."""
    session_id = state["session_id"]
    customer_id = state["customer_id"]
    query = state["query"]
    intent = state.get("intent", "general_question")
    memory_context = state.get("memory_context", "No previous conversation.")

    if intent == "out_of_scope":
        answer = OUT_OF_SCOPE_MESSAGE
    else:
        try:
            answer = generate_simple_response(query, memory_context)
        except Exception as e:
            log.error("simple_intent_llm_failed", error=str(e), intent=intent)
            answer = "I'm sorry, I'm experiencing a temporary issue. Please try again in a moment."

    events = []

    # Output guardrails
    if Config.GUARDRAILS_ENABLED:
        sanitized_text, was_modified, redactions = check_output_guardrails(answer)
        if was_modified:
            answer = sanitized_text
            log.warning("output_pii_redacted", redactions=redactions)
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
            intent=intent,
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
                intent=intent,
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
            "confidence": 0.9 if intent == "general_question" else 0.5,
            "sources": [],
            "reasoning_steps": 0,
            "tools_used": [],
        },
        "recommendations": recommendations,
    })
    events.append({"type": "response_complete", "payload": complete_payload})

    return {
        "framed_response": {"text": answer, "confidence": 0.9 if intent == "general_question" else 0.5, "sources": []},
        "recommendations": recommendations,
        "events_buffer": events,
    }
