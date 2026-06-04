"""Tests for context_loader node — session touch, history loading, previous intent extraction."""

from unittest.mock import patch, MagicMock

import pytest

from agent_service.graph.nodes.context_loader import load_context


def _make_state(session_id="sess-1", query="What is the price?"):
    return {
        "session_id": session_id,
        "original_query": query,
    }


def _make_turn(role, content, intent="", tool_calls=None):
    turn = MagicMock()
    turn.role = role
    turn.content = content
    turn.intent = intent
    turn.tool_calls = tool_calls or []
    return turn


class TestLoadContext:

    @patch("agent_service.graph.nodes.context_loader.build_memory_context")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_happy_path(self, mock_get_stub, mock_build_ctx):
        stub = MagicMock()
        mock_get_stub.return_value = stub

        user_turn = _make_turn("user", "Hello")
        asst_turn = _make_turn("assistant", "Hi there!", intent="general_question",
                               tool_calls=[MagicMock(tool_name="product_search")])

        stub.GetConversationHistory.return_value = MagicMock(turns=[user_turn, asst_turn])
        mock_build_ctx.return_value = "Memory context here"

        result = load_context(_make_state())

        assert result["memory_context"] == "Memory context here"
        assert result["previous_intent"] == "general_question"
        assert result["previous_entities"] == "product_search"
        assert len(result["history_turns"]) == 2
        stub.TouchSession.assert_called_once()
        stub.AddConversationTurn.assert_called_once()

    @patch("agent_service.graph.nodes.context_loader.build_memory_context")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_touch_session_failure_continues(self, mock_get_stub, mock_build_ctx):
        stub = MagicMock()
        mock_get_stub.return_value = stub
        stub.TouchSession.side_effect = Exception("Redis down")
        stub.GetConversationHistory.return_value = MagicMock(turns=[])
        mock_build_ctx.return_value = "No previous conversation."

        result = load_context(_make_state())

        # Should not raise — continues after warning
        assert result["memory_context"] == "No previous conversation."
        assert result["history_turns"] == []

    @patch("agent_service.graph.nodes.context_loader.build_memory_context")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_get_history_failure_returns_defaults(self, mock_get_stub, mock_build_ctx):
        stub = MagicMock()
        mock_get_stub.return_value = stub
        stub.GetConversationHistory.side_effect = Exception("Memory service down")

        result = load_context(_make_state())

        assert result["history_turns"] == []
        assert result["memory_context"] == "No previous conversation."
        assert result["previous_intent"] == ""
        assert result["previous_entities"] == ""
        mock_build_ctx.assert_not_called()

    @patch("agent_service.graph.nodes.context_loader.build_memory_context")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_store_turn_failure_continues(self, mock_get_stub, mock_build_ctx):
        stub = MagicMock()
        mock_get_stub.return_value = stub
        stub.GetConversationHistory.return_value = MagicMock(turns=[])
        stub.AddConversationTurn.side_effect = Exception("Write failed")
        mock_build_ctx.return_value = "No previous conversation."

        result = load_context(_make_state())

        # Should not raise
        assert "memory_context" in result

    @patch("agent_service.graph.nodes.context_loader.build_memory_context")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_no_assistant_turns_no_previous_intent(self, mock_get_stub, mock_build_ctx):
        stub = MagicMock()
        mock_get_stub.return_value = stub
        stub.GetConversationHistory.return_value = MagicMock(
            turns=[_make_turn("user", "Hello")]
        )
        mock_build_ctx.return_value = "context"

        result = load_context(_make_state())

        assert result["previous_intent"] == ""
        assert result["previous_entities"] == ""

    @patch("agent_service.graph.nodes.context_loader.build_memory_context")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_assistant_with_no_tool_calls(self, mock_get_stub, mock_build_ctx):
        stub = MagicMock()
        mock_get_stub.return_value = stub
        asst = _make_turn("assistant", "Hi!", intent="general_question", tool_calls=[])
        stub.GetConversationHistory.return_value = MagicMock(turns=[asst])
        mock_build_ctx.return_value = "ctx"

        result = load_context(_make_state())

        assert result["previous_intent"] == "general_question"
        assert result["previous_entities"] == ""

    @patch("agent_service.graph.nodes.context_loader.build_memory_context")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_multiple_tool_calls_joined(self, mock_get_stub, mock_build_ctx):
        stub = MagicMock()
        mock_get_stub.return_value = stub
        tc1 = MagicMock(tool_name="warranty_check")
        tc2 = MagicMock(tool_name="price_lookup")
        asst = _make_turn("assistant", "result", intent="comparison", tool_calls=[tc1, tc2])
        stub.GetConversationHistory.return_value = MagicMock(turns=[asst])
        mock_build_ctx.return_value = "ctx"

        result = load_context(_make_state())

        assert result["previous_entities"] == "warranty_check, price_lookup"

    @patch("agent_service.graph.nodes.context_loader.build_memory_context")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_picks_last_assistant_turn(self, mock_get_stub, mock_build_ctx):
        """Should use the most recent assistant turn (reversed iteration)."""
        stub = MagicMock()
        mock_get_stub.return_value = stub
        old_asst = _make_turn("assistant", "old", intent="price_check")
        user = _make_turn("user", "more please")
        new_asst = _make_turn("assistant", "new", intent="follow_up")
        stub.GetConversationHistory.return_value = MagicMock(turns=[old_asst, user, new_asst])
        mock_build_ctx.return_value = "ctx"

        result = load_context(_make_state())

        assert result["previous_intent"] == "follow_up"
