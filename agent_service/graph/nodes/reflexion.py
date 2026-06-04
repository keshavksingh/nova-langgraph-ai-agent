"""Reflexion node — store insight to TimescaleDB for persistent learning."""

import json

from google.protobuf.struct_pb2 import Struct
from google.protobuf import json_format

from shared.config import Config
from shared.logging_config import setup_logging

from agent_service.services import grpc_clients
from agent_service.services.llm_client import generate_reflexion_insight
from agent_service.graph.state import AgentState

import protos.memory_service_pb2 as memory_pb2

log = setup_logging("agent_service.reflexion")


def store_reflexion(state: AgentState) -> dict:
    """Store a reflexion insight if quality was poor. No-op if REFLEXION_ENABLED=false."""
    if not Config.REFLEXION_ENABLED:
        return {}

    original_score = state.get("reflection_score")
    if original_score is None or original_score >= Config.REFLEXION_INSIGHT_THRESHOLD:
        return {}

    session_id = state["session_id"]
    customer_id = state["customer_id"]
    query = state["query"]
    intent = state.get("intent", "general_question")
    tools_used = state.get("tools_used", [])
    last_evaluation = state.get("last_evaluation", {})
    refined_score = state.get("refined_score")

    events = []

    try:
        insight = generate_reflexion_insight(
            query, intent, tools_used, last_evaluation, original_score, refined_score
        )
        if insight is None:
            return {}

        memory_stub = grpc_clients.get_memory_stub()
        summary = insight.get("suggested_improvement", "")
        if not summary:
            summary = insight.get("failure_reason", "Unspecified learning")

        metadata_struct = Struct()
        json_format.ParseDict({
            "query_pattern": insight.get("query_pattern", ""),
            "intent": intent,
            "failure_reason": insight.get("failure_reason", ""),
            "suggested_improvement": insight.get("suggested_improvement", ""),
            "original_score": original_score,
            "refined_score": refined_score,
            "tools_used": tools_used,
        }, metadata_struct)

        refinement_helped = (refined_score if refined_score is not None else 0) > (original_score if original_score is not None else 0)

        memory_stub.StoreEpisodicMemory(memory_pb2.StoreEpisodicRequest(
            customer_id=customer_id,
            session_id=session_id,
            event_type="reflexion_insight",
            summary=summary,
            key_topics=insight.get("key_topics", []),
            resolution_status="resolved" if refinement_helped else "unresolved",
            metadata=metadata_struct,
        ), timeout=Config.GRPC_TIMEOUT_MEMORY)

        log.info("reflexion_insight_stored",
                 original_score=original_score,
                 refined_score=refined_score)

        events.append({
            "type": "reflexion_learning",
            "payload": json.dumps({"message": "Learning from this interaction..."}),
        })

    except Exception as e:
        log.warning("reflexion_insight_store_failed", error=str(e))

    if events:
        return {"events_buffer": events}
    return {}
