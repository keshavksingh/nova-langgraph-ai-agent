"""Tests for graph construction — build_agent_graph compiles correctly with all nodes and edges."""

import pytest

from agent_service.graph.main_graph import build_agent_graph


EXPECTED_NODES = {
    "load_context",
    "check_input_guardrails",
    "rewrite_query",
    "classify_intent",
    "generate_plan",
    "run_react_loop",
    "run_multi_agent",
    "frame_response",
    "run_reflection",
    "check_output_guardrails",
    "store_reflexion",
    "store_evaluation",
    "deliver_response",
    "handle_session_query",
    "handle_out_of_scope",
    "handle_simple_intent",
    "handle_clarification",
}


def _edge_pairs(graph):
    """Extract (source, target) tuples from LangGraph Edge namedtuples."""
    return {(e.source, e.target) for e in graph.edges}


class TestBuildAgentGraph:

    def test_compiles_without_error(self):
        """build_agent_graph() should compile the StateGraph successfully."""
        compiled = build_agent_graph()
        assert compiled is not None

    def test_all_expected_nodes_registered(self):
        compiled = build_agent_graph()
        graph_nodes = set(compiled.get_graph().nodes.keys())
        graph_nodes.discard("__start__")
        graph_nodes.discard("__end__")
        assert EXPECTED_NODES == graph_nodes

    def test_node_count(self):
        compiled = build_agent_graph()
        graph_nodes = set(compiled.get_graph().nodes.keys())
        graph_nodes.discard("__start__")
        graph_nodes.discard("__end__")
        assert len(graph_nodes) == 17

    def test_entry_point_is_load_context(self):
        compiled = build_agent_graph()
        edges = _edge_pairs(compiled.get_graph())
        assert ("__start__", "load_context") in edges

    def test_terminal_nodes_connect_to_end(self):
        compiled = build_agent_graph()
        edges = _edge_pairs(compiled.get_graph())
        terminal_nodes = [
            "handle_session_query",
            "handle_out_of_scope",
            "handle_clarification",
            "handle_simple_intent",
            "deliver_response",
        ]
        for node in terminal_nodes:
            assert (node, "__end__") in edges, f"{node} should connect to __end__"

    def test_post_processing_chain(self):
        """Verify the linear post-processing pipeline is wired correctly."""
        compiled = build_agent_graph()
        edges = _edge_pairs(compiled.get_graph())

        chain = [
            ("frame_response", "run_reflection"),
            ("run_reflection", "check_output_guardrails"),
            ("check_output_guardrails", "store_reflexion"),
            ("store_reflexion", "store_evaluation"),
            ("store_evaluation", "deliver_response"),
        ]
        for src, tgt in chain:
            assert (src, tgt) in edges, f"Edge {src} -> {tgt} missing"

    def test_execution_paths_converge_to_frame_response(self):
        """Both run_react_loop and run_multi_agent should converge to frame_response."""
        compiled = build_agent_graph()
        edges = _edge_pairs(compiled.get_graph())
        assert ("run_react_loop", "frame_response") in edges
        assert ("run_multi_agent", "frame_response") in edges

    def test_guardrail_blocked_goes_to_end(self):
        compiled = build_agent_graph()
        edges = _edge_pairs(compiled.get_graph())
        assert ("check_input_guardrails", "__end__") in edges

    def test_guardrail_continue_goes_to_rewrite(self):
        compiled = build_agent_graph()
        edges = _edge_pairs(compiled.get_graph())
        assert ("check_input_guardrails", "rewrite_query") in edges

    def test_intent_classification_branches(self):
        compiled = build_agent_graph()
        edges = _edge_pairs(compiled.get_graph())
        assert ("classify_intent", "handle_session_query") in edges
        assert ("classify_intent", "handle_out_of_scope") in edges
        assert ("classify_intent", "handle_clarification") in edges
        assert ("classify_intent", "generate_plan") in edges

    def test_planning_branches(self):
        compiled = build_agent_graph()
        edges = _edge_pairs(compiled.get_graph())
        assert ("generate_plan", "handle_simple_intent") in edges
        assert ("generate_plan", "run_multi_agent") in edges
        assert ("generate_plan", "run_react_loop") in edges
