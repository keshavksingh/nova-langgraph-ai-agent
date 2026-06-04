"""Tests for evaluation_storage node — metric storage, feature flag, error handling."""

import time
from unittest.mock import patch, MagicMock

import pytest

from agent_service.graph.nodes.evaluation_storage import store_evaluation


def _make_state(**overrides):
    base = {
        "session_id": "sess-1",
        "customer_id": "cust-1",
        "query": "What is the warranty?",
        "intent": "warranty_question",
        "framed_response": {
            "text": "The warranty is 6 months.",
            "confidence": 0.88,
        },
        "tools_used": ["warranty_check"],
        "react_steps": [{"iteration": 1}],
        "reflection_score": 0.85,
        "start_time": time.time() - 2.5,  # 2.5 seconds ago
    }
    base.update(overrides)
    return base


class TestStoreEvaluation:

    def test_disabled_returns_empty(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.EVALUATION_STORAGE_ENABLED", False)
        result = store_evaluation(_make_state())
        assert result == {}

    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_stores_evaluation_record(self, mock_get_stub, monkeypatch):
        monkeypatch.setattr("shared.config.Config.EVALUATION_STORAGE_ENABLED", True)
        stub = MagicMock()
        mock_get_stub.return_value = stub

        result = store_evaluation(_make_state())

        assert result == {}
        stub.StoreEpisodicMemory.assert_called_once()
        call_args = stub.StoreEpisodicMemory.call_args[0][0]
        assert call_args.event_type == "evaluation_record"
        assert call_args.customer_id == "cust-1"
        assert call_args.session_id == "sess-1"
        assert "warranty_question" in call_args.key_topics
        assert "warranty_check" in call_args.key_topics
        assert call_args.resolution_status == "resolved"

    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_summary_format(self, mock_get_stub, monkeypatch):
        monkeypatch.setattr("shared.config.Config.EVALUATION_STORAGE_ENABLED", True)
        stub = MagicMock()
        mock_get_stub.return_value = stub

        store_evaluation(_make_state())

        summary = stub.StoreEpisodicMemory.call_args[0][0].summary
        assert "intent=warranty_question" in summary
        assert "confidence=0.88" in summary
        assert "latency=" in summary

    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_storage_failure_swallowed(self, mock_get_stub, monkeypatch):
        monkeypatch.setattr("shared.config.Config.EVALUATION_STORAGE_ENABLED", True)
        stub = MagicMock()
        stub.StoreEpisodicMemory.side_effect = Exception("DB down")
        mock_get_stub.return_value = stub

        result = store_evaluation(_make_state())

        # Should not raise, returns empty dict
        assert result == {}

    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_missing_framed_response(self, mock_get_stub, monkeypatch):
        monkeypatch.setattr("shared.config.Config.EVALUATION_STORAGE_ENABLED", True)
        stub = MagicMock()
        mock_get_stub.return_value = stub

        state = _make_state()
        state["framed_response"] = {}

        result = store_evaluation(state)

        # Should still work with defaults
        assert result == {}
        stub.StoreEpisodicMemory.assert_called_once()

    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_none_reflection_score(self, mock_get_stub, monkeypatch):
        monkeypatch.setattr("shared.config.Config.EVALUATION_STORAGE_ENABLED", True)
        stub = MagicMock()
        mock_get_stub.return_value = stub

        store_evaluation(_make_state(reflection_score=None))

        stub.StoreEpisodicMemory.assert_called_once()

    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_empty_tools_and_steps(self, mock_get_stub, monkeypatch):
        monkeypatch.setattr("shared.config.Config.EVALUATION_STORAGE_ENABLED", True)
        stub = MagicMock()
        mock_get_stub.return_value = stub

        store_evaluation(_make_state(tools_used=[], react_steps=[]))

        call_args = stub.StoreEpisodicMemory.call_args[0][0]
        assert "warranty_question" in call_args.key_topics
