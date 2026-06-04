"""Tests for response_delivery node — token streaming, turn storage, recommendations."""

import json
from unittest.mock import patch, MagicMock

import pytest

from agent_service.graph.nodes.response_delivery import deliver_response, _build_tool_call_protos


def _make_state(**overrides):
    base = {
        "session_id": "sess-1",
        "customer_id": "cust-1",
        "query": "What is the price?",
        "intent": "price_check",
        "framed_response": {
            "text": "The price is $299.",
            "confidence": 0.88,
            "sources": ["price_lookup"],
        },
        "tools_used": ["price_lookup"],
        "react_steps": [{"iteration": 1}],
    }
    base.update(overrides)
    return base


class TestBuildToolCallProtos:

    def test_empty_list(self):
        result = _build_tool_call_protos([])
        assert result == []

    def test_single_tool(self):
        result = _build_tool_call_protos(["warranty_check"])
        assert len(result) == 1
        assert result[0].tool_name == "warranty_check"

    def test_multiple_tools(self):
        result = _build_tool_call_protos(["product_search", "price_lookup"])
        assert len(result) == 2
        assert result[0].tool_name == "product_search"
        assert result[1].tool_name == "price_lookup"


class TestDeliverResponse:

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_streams_tokens_and_response_complete(self, mock_mem, mock_rec):
        mock_mem.return_value = MagicMock()
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=["Try X"]))
        )

        result = deliver_response(_make_state())

        event_types = [e["type"] for e in result["events_buffer"]]
        assert "token" in event_types
        assert "response_complete" in event_types

        # Tokens split by space
        token_events = [e for e in result["events_buffer"] if e["type"] == "token"]
        assert len(token_events) == 4  # "The", "price", "is", "$299."

        # response_complete is last
        assert result["events_buffer"][-1]["type"] == "response_complete"

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_response_complete_payload(self, mock_mem, mock_rec):
        mock_mem.return_value = MagicMock()
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=["Ask about warranty"]))
        )

        result = deliver_response(_make_state())

        complete = json.loads(result["events_buffer"][-1]["payload"])
        assert complete["response"]["text"] == "The price is $299."
        assert complete["response"]["confidence"] == 0.88
        assert complete["response"]["sources"] == ["price_lookup"]
        assert complete["response"]["reasoning_steps"] == 1
        assert complete["response"]["tools_used"] == ["price_lookup"]
        assert complete["recommendations"] == ["Ask about warranty"]

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_stores_assistant_turn(self, mock_mem, mock_rec):
        stub = MagicMock()
        mock_mem.return_value = stub
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=[]))
        )

        deliver_response(_make_state())

        req = stub.AddConversationTurn.call_args[0][0]
        assert req.role == "assistant"
        assert req.content == "The price is $299."
        assert req.intent == "price_check"

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_memory_failure_continues(self, mock_mem, mock_rec):
        stub = MagicMock()
        stub.AddConversationTurn.side_effect = Exception("Memory down")
        mock_mem.return_value = stub
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=[]))
        )

        result = deliver_response(_make_state())
        assert result["events_buffer"][-1]["type"] == "response_complete"

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_rec_failure_returns_empty_recs(self, mock_mem, mock_rec):
        mock_mem.return_value = MagicMock()
        rec_stub = MagicMock()
        rec_stub.GetFollowUpRecommendations.side_effect = Exception("Rec down")
        mock_rec.return_value = rec_stub

        result = deliver_response(_make_state())
        assert result["recommendations"] == []

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_empty_framed_response(self, mock_mem, mock_rec):
        mock_mem.return_value = MagicMock()
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=[]))
        )

        result = deliver_response(_make_state(framed_response={}))

        complete = json.loads(result["events_buffer"][-1]["payload"])
        assert complete["response"]["text"] == ""
        assert complete["response"]["confidence"] == 0.7

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_none_framed_response(self, mock_mem, mock_rec):
        mock_mem.return_value = MagicMock()
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=[]))
        )

        result = deliver_response(_make_state(framed_response=None))

        complete = json.loads(result["events_buffer"][-1]["payload"])
        assert complete["response"]["text"] == ""
