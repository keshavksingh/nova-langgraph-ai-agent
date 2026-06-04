"""Response framer node — LLM response polishing via llm_service gRPC."""

from shared.logging_config import setup_logging

from agent_service.services.llm_client import frame_response
from agent_service.graph.state import AgentState

log = setup_logging("agent_service.response_framer")


def frame_response_node(state: AgentState) -> dict:
    """Frame the final answer into a polished response with confidence and sources."""
    query = state["query"]
    final_answer = state.get("final_answer", "")
    tools_used = state.get("tools_used", [])
    steps = state.get("react_steps", [])
    memory_context = state.get("memory_context", "No previous conversation.")

    if not final_answer:
        return {
            "framed_response": {
                "text": "I'm sorry, I couldn't find an answer to your question.",
                "confidence": 0.3,
                "sources": [],
            },
        }

    try:
        framed = frame_response(query, final_answer, tools_used, len(steps),
                                memory_context=memory_context)
    except Exception:
        framed = {"text": final_answer, "confidence": 0.7, "sources": []}

    return {
        "framed_response": framed,
    }
