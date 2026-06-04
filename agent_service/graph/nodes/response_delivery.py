"""Response delivery node — stream tokens, store turn, get recommendations."""

import json

from shared.config import Config
from shared.logging_config import setup_logging

from agent_service.services import grpc_clients
from agent_service.graph.state import AgentState

import protos.memory_service_pb2 as memory_pb2
import protos.recommendation_service_pb2 as rec_pb2

log = setup_logging("agent_service.response_delivery")


def _build_tool_call_protos(tools_used):
    """Build a list of memory_pb2.ToolCall messages from a list of tool names."""
    return [memory_pb2.ToolCall(tool_name=t) for t in tools_used]


def deliver_response(state: AgentState) -> dict:
    """Stream tokens, store assistant turn, get recommendations, emit response_complete."""
    session_id = state["session_id"]
    customer_id = state["customer_id"]
    query = state["query"]
    intent = state.get("intent", "general_question")
    framed = state.get("framed_response") or {}
    tools_used = state.get("tools_used", [])
    steps = state.get("react_steps", [])

    response_text = framed.get("text", "")
    confidence = framed.get("confidence", 0.7)
    sources = framed.get("sources", [])

    events = []

    # Stream tokens
    for word in response_text.split(" "):
        events.append({"type": "token", "payload": word + " "})

    # Store assistant turn
    try:
        memory_stub = grpc_clients.get_memory_stub()
        memory_stub.AddConversationTurn(memory_pb2.AddTurnRequest(
            session_id=session_id,
            role="assistant",
            content=response_text,
            intent=intent,
            confidence=confidence,
            tool_calls=_build_tool_call_protos(tools_used),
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
                last_response=response_text[:500],
                intent=intent,
                customer_id=customer_id,
            ),
            timeout=Config.GRPC_TIMEOUT_RECOMMENDATION,
        )
        recommendations = list(rec_response.suggestions)
    except Exception as e:
        log.warning("get_recommendations_failed", error=str(e))

    # Send response_complete event
    complete_payload = json.dumps({
        "response": {
            "text": response_text,
            "confidence": confidence,
            "sources": sources,
            "reasoning_steps": len(steps),
            "tools_used": tools_used,
        },
        "recommendations": recommendations,
    })
    events.append({"type": "response_complete", "payload": complete_payload})

    return {
        "recommendations": recommendations,
        "events_buffer": events,
    }
