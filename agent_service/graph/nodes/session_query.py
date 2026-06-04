"""Session query handler node — answer meta-queries about conversation history."""

import json

from shared.config import Config
from shared.logging_config import setup_logging

from agent_service.utils.guardrails import check_output_guardrails
from agent_service.services import grpc_clients
from agent_service.graph.state import AgentState

import protos.memory_service_pb2 as memory_pb2
import protos.recommendation_service_pb2 as rec_pb2

log = setup_logging("agent_service.session_query")


def handle_session_query(state: AgentState) -> dict:
    """Handle meta/session queries by responding from conversation history."""
    session_id = state["session_id"]
    customer_id = state["customer_id"]
    query = state["query"]
    history_turns = state.get("history_turns", [])

    if not history_turns:
        answer = "This is the start of our conversation — you haven't asked any questions yet!"
    else:
        user_queries = []
        for turn in history_turns:
            if turn.role == "user":
                user_queries.append(turn.content)

        if not user_queries:
            answer = "I don't see any previous questions in this session."
        else:
            lines = ["Here are the queries you've asked in this session:\n"]
            for i, q in enumerate(user_queries, 1):
                lines.append(f"{i}. {q}")
            answer = "\n".join(lines)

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
            intent="session_query",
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
                intent="session_query",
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
            "confidence": 1.0,
            "sources": [],
            "reasoning_steps": 0,
            "tools_used": [],
        },
        "recommendations": recommendations,
    })
    events.append({"type": "response_complete", "payload": complete_payload})

    return {
        "framed_response": {"text": answer, "confidence": 1.0, "sources": []},
        "recommendations": recommendations,
        "events_buffer": events,
    }
