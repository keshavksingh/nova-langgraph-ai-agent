"""Load session context + conversation history from memory_service."""

import protos.memory_service_pb2 as memory_pb2

from shared.config import Config
from shared.logging_config import setup_logging

from agent_service.services import grpc_clients
from agent_service.utils.memory_context import build_memory_context
from agent_service.graph.state import AgentState

log = setup_logging("agent_service.context_loader")


def load_context(state: AgentState) -> dict:
    """Load session and conversation history from memory_service.

    Touches the session (refresh TTL), fetches history, builds memory context,
    extracts previous intent/entities, and stores the user turn.
    """
    session_id = state["session_id"]
    query = state["original_query"]

    memory_stub = grpc_clients.get_memory_stub()

    # Touch session (refresh TTL)
    try:
        memory_stub.TouchSession(
            memory_pb2.TouchSessionRequest(session_id=session_id),
            timeout=Config.GRPC_TIMEOUT_MEMORY,
        )
    except Exception as e:
        log.warning("touch_session_failed", error=str(e))

    # Get conversation history
    history_turns = []
    memory_context = "No previous conversation."
    try:
        history_resp = memory_stub.GetConversationHistory(
            memory_pb2.GetHistoryRequest(session_id=session_id, limit=10),
            timeout=Config.GRPC_TIMEOUT_MEMORY,
        )
        history_turns = list(history_resp.turns)
        memory_context = build_memory_context(history_turns)
    except Exception as e:
        log.warning("get_history_failed", error=str(e))

    # Extract previous assistant turn's intent and tool_calls for follow-up detection
    previous_intent = ""
    previous_entities = ""
    for turn in reversed(history_turns):
        if turn.role == "assistant":
            previous_intent = getattr(turn, "intent", "") or ""
            tc_list = list(turn.tool_calls) if turn.tool_calls else []
            if tc_list:
                previous_entities = ", ".join(tc.tool_name for tc in tc_list if tc.tool_name)
            break

    # Store user turn
    try:
        memory_stub.AddConversationTurn(memory_pb2.AddTurnRequest(
            session_id=session_id,
            role="user",
            content=query,
        ), timeout=Config.GRPC_TIMEOUT_MEMORY)
    except Exception as e:
        log.warning("store_turn_failed", error=str(e))

    return {
        "history_turns": history_turns,
        "memory_context": memory_context,
        "previous_intent": previous_intent,
        "previous_entities": previous_entities,
    }
