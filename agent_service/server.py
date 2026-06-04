"""Agent Service — slim gRPC server that delegates to the LangGraph state machine.

The graph replaces the previous 2270-line procedural pipeline. Each node appends
events to ``events_buffer``. This server drains those events after each graph step
and yields ``AgentEvent`` proto messages, preserving the exact same streaming
contract that the gateway consumes.
"""

import json
import sys
import time

import grpc
from concurrent import futures

sys.path.append("..")

import protos.agent_service_pb2 as agent_pb2
import protos.agent_service_pb2_grpc as agent_pb2_grpc
import protos.memory_service_pb2 as memory_pb2

from shared.config import Config
from shared.logging_config import setup_logging

from agent_service.graph import build_agent_graph
from agent_service.services import grpc_clients

log = setup_logging("agent_service")


class AgentServiceServicer(agent_pb2_grpc.AgentServiceServicer):

    def __init__(self):
        self._graph = build_agent_graph()

    def ProcessQuery(self, request, context):
        """Process a user query by running the LangGraph and streaming events."""
        session_id = request.session_id
        customer_id = request.customer_id
        query = request.query

        log.info("query_received", session_id=session_id, query=query)

        initial_state = {
            "session_id": session_id,
            "customer_id": customer_id,
            "original_query": query,
            "query": query,
            "start_time": time.time(),
            # Initialize all list/dict fields to avoid KeyError in nodes
            "history_turns": [],
            "memory_context": "No previous conversation.",
            "previous_intent": "",
            "previous_entities": "",
            "input_guardrail_safe": True,
            "input_guardrail_issues": [],
            "intent_result": None,
            "intent": "general_question",
            "confidence": 0.5,
            "domain_relevance": 0.5,
            "plan": None,
            "plan_steps": [],
            "needs_multi_agent": False,
            "tool_descriptions": "",
            "available_tools": [],
            "tool_schemas": {},
            "react_steps": [],
            "tools_used": [],
            "final_answer": None,
            "react_iteration": 0,
            "reflexion_context": "",
            "_pending_thought": "",
            "_pending_action": None,
            "_pending_action_input": None,
            "specialist_results": [],
            "synthesized_answer": None,
            "framed_response": None,
            "reflection_score": None,
            "refined_score": None,
            "last_evaluation": None,
            "output_sanitized": False,
            "output_redactions": [],
            "recommendations": [],
            "events_buffer": [],
            "route": "",
            "error": None,
        }

        try:
            for step_output in self._graph.stream(initial_state):
                for node_name, state_update in step_output.items():
                    if state_update is None:
                        continue
                    for event_dict in state_update.get("events_buffer", []):
                        yield agent_pb2.AgentEvent(
                            type=event_dict["type"],
                            payload=event_dict["payload"],
                        )
        except Exception as e:
            log.error("graph_execution_failed", error=str(e))
            yield agent_pb2.AgentEvent(
                type="error",
                payload=json.dumps({"message": str(e), "code": "GRAPH_ERROR"}),
            )

    def SubmitClarification(self, request, context):
        """Handle a clarification response by re-processing with enriched context."""
        session_id = request.session_id
        selected = request.selected_option
        freetext = request.freetext

        log.info("clarification_received", session_id=session_id, selected=selected)

        memory_stub = grpc_clients.get_memory_stub()

        # Get the last user query from history
        try:
            history_resp = memory_stub.GetConversationHistory(
                memory_pb2.GetHistoryRequest(session_id=session_id, limit=5),
                timeout=Config.GRPC_TIMEOUT_MEMORY,
            )
            last_query = ""
            for turn in reversed(list(history_resp.turns)):
                if turn.role == "user":
                    last_query = turn.content
                    break
        except Exception:
            last_query = freetext or selected

        # Build enriched query
        if freetext:
            enriched_query = f"{last_query} — {freetext}"
        else:
            intent_map = {
                "product_inquiry": "I'm looking for product information",
                "price_check": "I want to know about prices",
                "warranty_question": "I have a warranty question",
                "comparison": "I want to compare products",
            }
            if ":" in selected:
                base_intent, product_name = selected.split(":", 1)
                base_phrase = intent_map.get(base_intent, base_intent)
                enriched_query = f"{last_query} — {base_phrase} about {product_name}"
            else:
                enriched_query = f"{last_query} — {intent_map.get(selected, selected)}"

        # Get customer_id from session
        try:
            session_resp = memory_stub.GetSession(
                memory_pb2.GetSessionRequest(session_id=session_id),
                timeout=Config.GRPC_TIMEOUT_MEMORY,
            )
            customer_id = session_resp.customer_id
        except Exception:
            customer_id = ""

        # Re-process with enriched query
        enriched_request = type("Request", (), {
            "session_id": session_id,
            "customer_id": customer_id,
            "query": enriched_query,
        })()

        yield from self.ProcessQuery(enriched_request, context)


# ── Server Startup ────────────────────────────────────────────────

def serve():
    with open(Config.TLS_SERVER_CERT, "rb") as f:
        server_cert = f.read()
    with open(Config.TLS_SERVER_KEY, "rb") as f:
        server_key = f.read()
    with open(Config.TLS_CA_CERT, "rb") as f:
        ca_cert = f.read()
    credentials = grpc.ssl_server_credentials(
        [(server_key, server_cert)],
        root_certificates=ca_cert,
        require_client_auth=False,
    )

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    agent_pb2_grpc.add_AgentServiceServicer_to_server(AgentServiceServicer(), server)
    server.add_secure_port("[::]:50054", credentials)
    server.start()
    log.info("server_started", port=50054, tls=True)
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
