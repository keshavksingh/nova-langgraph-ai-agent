"""Top-level StateGraph construction — nodes + edges for the agent pipeline.

Graph Topology:
    START
      |
      v
    load_context
      |
      v
    check_input_guardrails
      |
      +-- (blocked?) --> END
      |
      v
    rewrite_query
      |
      v
    classify_intent
      |
      +-- route_after_intent:
      |     +-- session_query    --> handle_session_query --> END
      |     +-- out_of_scope     --> handle_out_of_scope  --> END
      |     +-- clarification    --> handle_clarification --> END
      |     +-- planning         --> generate_plan
      |                                |
      |                          route_after_planning:
      |                                +-- simple_intent --> handle_simple_intent --> END
      |                                +-- multi_agent   --> run_multi_agent --------+
      |                                +-- react_loop    --> run_react_loop ---------+
      |                                                                              |
      +----------------------------------------------------------------------<-------+
      |
      v
    frame_response
      |
      v
    run_reflection
      |
      v
    check_output_guardrails
      |
      v
    store_reflexion
      |
      v
    store_evaluation
      |
      v
    deliver_response
      |
      v
    END
"""

from langgraph.graph import StateGraph, END

from agent_service.graph.state import AgentState

# Node functions
from agent_service.graph.nodes.context_loader import load_context
from agent_service.graph.nodes.input_guardrails import check_input_guardrails_node
from agent_service.graph.nodes.query_rewriter import rewrite_query_node
from agent_service.graph.nodes.intent_classifier import classify_intent_node
from agent_service.graph.nodes.planner import generate_plan_node
from agent_service.graph.nodes.react_loop import run_react_loop
from agent_service.graph.nodes.multi_agent import run_multi_agent
from agent_service.graph.nodes.response_framer import frame_response_node
from agent_service.graph.nodes.reflection import run_reflection
from agent_service.graph.nodes.output_guardrails import check_output_guardrails_node
from agent_service.graph.nodes.reflexion import store_reflexion
from agent_service.graph.nodes.evaluation_storage import store_evaluation
from agent_service.graph.nodes.response_delivery import deliver_response
from agent_service.graph.nodes.session_query import handle_session_query
from agent_service.graph.nodes.out_of_scope import handle_out_of_scope
from agent_service.graph.nodes.simple_intent import handle_simple_intent
from agent_service.graph.nodes.clarification import handle_clarification

# Router functions
from agent_service.graph.nodes.router import (
    route_after_guardrails,
    route_after_intent,
    route_after_planning,
)


def build_agent_graph():
    """Build and compile the complete agent StateGraph."""
    graph = StateGraph(AgentState)

    # ── Register all nodes ───────────────────────────────────────
    graph.add_node("load_context", load_context)
    graph.add_node("check_input_guardrails", check_input_guardrails_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("classify_intent", classify_intent_node)
    graph.add_node("generate_plan", generate_plan_node)
    graph.add_node("run_react_loop", run_react_loop)
    graph.add_node("run_multi_agent", run_multi_agent)
    graph.add_node("frame_response", frame_response_node)
    graph.add_node("run_reflection", run_reflection)
    graph.add_node("check_output_guardrails", check_output_guardrails_node)
    graph.add_node("store_reflexion", store_reflexion)
    graph.add_node("store_evaluation", store_evaluation)
    graph.add_node("deliver_response", deliver_response)

    # Terminal nodes (self-contained: stream + store + recommend + complete)
    graph.add_node("handle_session_query", handle_session_query)
    graph.add_node("handle_out_of_scope", handle_out_of_scope)
    graph.add_node("handle_simple_intent", handle_simple_intent)
    graph.add_node("handle_clarification", handle_clarification)

    # ── Entry point ──────────────────────────────────────────────
    graph.set_entry_point("load_context")

    # ── Linear edges ─────────────────────────────────────────────
    graph.add_edge("load_context", "check_input_guardrails")

    # ── Conditional: after guardrails ────────────────────────────
    graph.add_conditional_edges(
        "check_input_guardrails",
        route_after_guardrails,
        {
            "blocked": END,
            "continue": "rewrite_query",
        },
    )

    graph.add_edge("rewrite_query", "classify_intent")

    # ── Conditional: after intent classification ─────────────────
    graph.add_conditional_edges(
        "classify_intent",
        route_after_intent,
        {
            "session_query": "handle_session_query",
            "out_of_scope": "handle_out_of_scope",
            "clarification": "handle_clarification",
            "planning": "generate_plan",
        },
    )

    # Terminal nodes go straight to END
    graph.add_edge("handle_session_query", END)
    graph.add_edge("handle_out_of_scope", END)
    graph.add_edge("handle_clarification", END)

    # ── Conditional: after planning ──────────────────────────────
    graph.add_conditional_edges(
        "generate_plan",
        route_after_planning,
        {
            "simple_intent": "handle_simple_intent",
            "multi_agent": "run_multi_agent",
            "react_loop": "run_react_loop",
        },
    )

    graph.add_edge("handle_simple_intent", END)

    # Both execution paths converge to framing
    graph.add_edge("run_react_loop", "frame_response")
    graph.add_edge("run_multi_agent", "frame_response")

    # ── Post-processing pipeline ─────────────────────────────────
    graph.add_edge("frame_response", "run_reflection")
    graph.add_edge("run_reflection", "check_output_guardrails")
    graph.add_edge("check_output_guardrails", "store_reflexion")
    graph.add_edge("store_reflexion", "store_evaluation")
    graph.add_edge("store_evaluation", "deliver_response")
    graph.add_edge("deliver_response", END)

    return graph.compile()
