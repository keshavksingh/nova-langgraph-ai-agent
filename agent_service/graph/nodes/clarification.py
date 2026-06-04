"""Clarification handler node — handle clarification flow."""

import json

from shared.config import Config
from shared.logging_config import setup_logging

from agent_service.utils.clarification import build_clarification_options
from agent_service.services import grpc_clients
from agent_service.graph.state import AgentState

import protos.memory_service_pb2 as memory_pb2

log = setup_logging("agent_service.clarification")


def handle_clarification(state: AgentState) -> dict:
    """Emit a clarification event when the intent is ambiguous."""
    session_id = state["session_id"]
    intent_result = state.get("intent_result", {})
    confidence = state.get("confidence", 0.5)

    clarification_question = intent_result.get("clarification_question", "Could you provide more details?")

    # Store the clarification turn
    try:
        memory_stub = grpc_clients.get_memory_stub()
        memory_stub.AddConversationTurn(memory_pb2.AddTurnRequest(
            session_id=session_id,
            role="assistant",
            content=clarification_question,
            intent="clarification",
            confidence=confidence,
        ), timeout=Config.GRPC_TIMEOUT_MEMORY)
    except Exception as e:
        log.warning("store_clarification_turn_failed", error=str(e))

    clarification_payload = json.dumps({
        "message": clarification_question,
        "options": build_clarification_options(intent_result),
        "allow_freetext": True,
    })

    return {
        "events_buffer": [
            {
                "type": "clarification",
                "payload": clarification_payload,
            },
            {
                "type": "response_complete",
                "payload": json.dumps({
                    "response": {
                        "text": clarification_question,
                        "confidence": confidence,
                        "sources": [],
                        "reasoning_steps": 0,
                        "tools_used": [],
                    },
                    "recommendations": [],
                    "requires_clarification": True,
                }),
            },
        ],
    }
