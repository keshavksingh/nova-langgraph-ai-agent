"""Evaluation storage node — store metrics to TimescaleDB."""

import time

from google.protobuf.struct_pb2 import Struct
from google.protobuf import json_format

from shared.config import Config
from shared.logging_config import setup_logging

from agent_service.services import grpc_clients
from agent_service.graph.state import AgentState

import protos.memory_service_pb2 as memory_pb2

log = setup_logging("agent_service.evaluation_storage")


def store_evaluation(state: AgentState) -> dict:
    """Store structured evaluation data to TimescaleDB. No-op if EVALUATION_STORAGE_ENABLED=false."""
    if not Config.EVALUATION_STORAGE_ENABLED:
        return {}

    session_id = state["session_id"]
    customer_id = state["customer_id"]
    query = state["query"]
    intent = state.get("intent", "general_question")
    framed = state.get("framed_response", {})
    tools_used = state.get("tools_used", [])
    steps = state.get("react_steps", [])
    reflection_score = state.get("reflection_score")
    start_time = state["start_time"]

    response_text = framed.get("text", "")
    confidence = framed.get("confidence", 0.7)

    try:
        elapsed = time.time() - start_time
        memory_stub = grpc_clients.get_memory_stub()

        metadata_struct = Struct()
        json_format.ParseDict({
            "query": query,
            "intent": intent,
            "confidence": confidence,
            "reflection_score": reflection_score,
            "tools_used": tools_used,
            "reasoning_steps": len(steps),
            "latency_ms": int(elapsed * 1000),
            "response_length": len(response_text),
        }, metadata_struct)

        memory_stub.StoreEpisodicMemory(memory_pb2.StoreEpisodicRequest(
            customer_id=customer_id,
            session_id=session_id,
            event_type="evaluation_record",
            summary=f"Evaluation: intent={intent}, confidence={confidence:.2f}, latency={int(elapsed * 1000)}ms",
            key_topics=[intent] + tools_used,
            resolution_status="resolved",
            metadata=metadata_struct,
        ), timeout=Config.GRPC_TIMEOUT_MEMORY)

        log.info("evaluation_record_stored",
                 intent=intent, confidence=confidence,
                 latency_ms=int(elapsed * 1000))
    except Exception as e:
        log.warning("evaluation_storage_failed", error=str(e))

    return {}
