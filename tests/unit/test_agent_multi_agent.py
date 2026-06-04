"""Tests for agent_service multi-agent orchestration — sub-loops and synthesis."""

import json
from unittest.mock import patch, MagicMock

import pytest

from agent_service.graph.nodes.multi_agent import _run_agent_sub_loop, run_multi_agent
from agent_service.prompts.templates import AGENT_REGISTRY


class TestRunAgentSubLoop:
    """Tests for _run_agent_sub_loop."""

    @patch("agent_service.services.grpc_clients.get_llm_stub")
    def test_answer_found(self, mock_get_llm):
        stub = MagicMock()
        mock_get_llm.return_value = stub

        stub.GenerateAnswer.return_value = MagicMock(
            completion="Thought: I can answer directly\nAnswer: The Widget costs $50."
        )

        result_text, tools_used, steps = _run_agent_sub_loop(
            "product_specialist", "how much is widget",
            "No previous conversation.",
            "- product_search: Search products",
            ["product_search", "price_lookup"],
            {},
        )
        assert "Widget costs $50" in result_text
        assert tools_used == []

    @patch("agent_service.services.grpc_clients.get_tool_stub")
    @patch("agent_service.services.grpc_clients.get_llm_stub")
    def test_preferred_tools(self, mock_get_llm, mock_get_tool):
        llm_stub = MagicMock()
        mock_get_llm.return_value = llm_stub
        tool_stub = MagicMock()
        mock_get_tool.return_value = tool_stub

        llm_stub.GenerateAnswer.side_effect = [
            MagicMock(completion='Thought: Search for products\nAction: product_search({"query": "widget"})'),
            MagicMock(completion="Thought: Found it\nAnswer: Widget is $50."),
        ]
        tool_stub.ExecuteTool.return_value = MagicMock(
            success=True, result='{"results": [{"product_name": "Widget", "price": 50}], "count": 1}'
        )

        result_text, tools_used, steps = _run_agent_sub_loop(
            "product_specialist", "find widget",
            "No previous conversation.",
            "- product_search: Search\n- price_lookup: Prices",
            ["product_search", "price_lookup"],
            {},
        )
        assert "product_search" in tools_used
        assert "Widget is $50" in result_text

    @patch("agent_service.services.grpc_clients.get_llm_stub")
    def test_max_iterations(self, mock_get_llm):
        stub = MagicMock()
        mock_get_llm.return_value = stub

        stub.GenerateAnswer.return_value = MagicMock(
            completion="Thought: Still thinking\nAction: unknown_tool({})"
        )

        result_text, tools_used, steps = _run_agent_sub_loop(
            "product_specialist", "complex query",
            "ctx", "- product_search: Search", ["product_search"], {},
        )
        assert result_text is not None


class TestRunMultiAgentNode:
    """Tests for run_multi_agent node."""

    @patch("agent_service.services.grpc_clients.get_llm_stub")
    def test_dispatches_specialists(self, mock_llm, monkeypatch):
        monkeypatch.setattr("shared.config.Config.MULTI_AGENT_ENABLED", True)

        llm_stub = MagicMock()
        mock_llm.return_value = llm_stub

        # Sub-loop answers immediately, synthesis call
        llm_stub.GenerateAnswer.side_effect = [
            MagicMock(completion="Thought: Done\nAnswer: Product findings."),
            MagicMock(completion="Thought: Done\nAnswer: Comparison findings."),
            MagicMock(completion="Combined synthesis of both specialists."),
        ]

        state = {
            "session_id": "sess-1",
            "customer_id": "cust-1",
            "query": "compare widgets",
            "intent": "comparison",
            "memory_context": "ctx",
            "start_time": 1000000000.0,
            "plan": {
                "needs_multi_agent": True,
                "specialist_agents": ["product_specialist", "comparison_specialist"],
                "plan_steps": [],
            },
            "tool_descriptions": "- product_search: Search",
            "available_tools": ["product_search"],
            "tool_schemas": {},
        }

        result = run_multi_agent(state)
        events = result.get("events_buffer", [])
        event_types = [e["type"] for e in events]
        assert "agent_started" in event_types
        assert "agent_complete" in event_types

    @patch("agent_service.services.grpc_clients.get_llm_stub")
    def test_events_emitted_per_agent(self, mock_llm, monkeypatch):
        monkeypatch.setattr("shared.config.Config.MULTI_AGENT_ENABLED", True)

        llm_stub = MagicMock()
        mock_llm.return_value = llm_stub

        llm_stub.GenerateAnswer.side_effect = [
            MagicMock(completion="Thought: Done\nAnswer: Result."),
            MagicMock(completion="Synthesized result."),
        ]

        state = {
            "session_id": "s",
            "customer_id": "c",
            "query": "warranty?",
            "intent": "warranty_question",
            "memory_context": "ctx",
            "start_time": 1000000000.0,
            "plan": {
                "needs_multi_agent": True,
                "specialist_agents": ["warranty_specialist"],
                "plan_steps": [],
            },
            "tool_descriptions": "- warranty_check: Check",
            "available_tools": ["warranty_check"],
            "tool_schemas": {},
        }

        result = run_multi_agent(state)
        events = result.get("events_buffer", [])
        started = [e for e in events if e["type"] == "agent_started"]
        completed = [e for e in events if e["type"] == "agent_complete"]
        assert len(started) == 1
        assert "warranty_specialist" in started[0]["payload"]

    @patch("agent_service.services.grpc_clients.get_llm_stub")
    def test_synthesis(self, mock_llm, monkeypatch):
        monkeypatch.setattr("shared.config.Config.MULTI_AGENT_ENABLED", True)

        llm_stub = MagicMock()
        mock_llm.return_value = llm_stub

        llm_stub.GenerateAnswer.side_effect = [
            MagicMock(completion="Thought: Done\nAnswer: Product info."),
            MagicMock(completion="Thought: Done\nAnswer: Comparison info."),
            MagicMock(completion="Combined synthesis of both specialists."),
        ]

        state = {
            "session_id": "s",
            "customer_id": "c",
            "query": "compare A and B",
            "intent": "comparison",
            "memory_context": "ctx",
            "start_time": 1000000000.0,
            "plan": {
                "needs_multi_agent": True,
                "specialist_agents": ["product_specialist", "comparison_specialist"],
                "plan_steps": [],
            },
            "tool_descriptions": "- product_search: S\n- product_compare: C",
            "available_tools": ["product_search", "product_compare"],
            "tool_schemas": {},
        }

        result = run_multi_agent(state)
        assert result.get("final_answer") is not None
