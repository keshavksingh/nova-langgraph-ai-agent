"""Tests for agent_service reflexion — persistent learning fetch and store."""

import json
from unittest.mock import patch, MagicMock

import pytest
from google.protobuf.struct_pb2 import Struct
from google.protobuf import json_format

from agent_service.graph.nodes.react_loop import _get_reflexion_insights
from agent_service.graph.nodes.reflexion import store_reflexion


def _make_struct(d):
    """Build a protobuf Struct from a dict."""
    s = Struct()
    if d:
        json_format.ParseDict(d, s)
    return s


class TestGetReflexionInsights:
    """Tests for _get_reflexion_insights."""

    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_returns_formatted_context(self, mock_get_mem, monkeypatch):
        monkeypatch.setattr("shared.config.Config.REFLEXION_ENABLED", True)
        monkeypatch.setattr("shared.config.Config.REFLEXION_MAX_INSIGHTS_PER_QUERY", 3)

        stub = MagicMock()
        mock_get_mem.return_value = stub

        memory = MagicMock()
        memory.summary = "Always include price when answering product queries"
        memory.key_topics = ["price", "product"]
        memory.metadata = _make_struct({"intent": "product_inquiry"})

        stub.GetEpisodicMemories.return_value = MagicMock(memories=[memory])

        result = _get_reflexion_insights("cust-1", "product_inquiry", "show me products")
        assert "Learnings from past interactions" in result
        assert "Always include price" in result

    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_intent_filter(self, mock_get_mem, monkeypatch):
        monkeypatch.setattr("shared.config.Config.REFLEXION_ENABLED", True)
        monkeypatch.setattr("shared.config.Config.REFLEXION_MAX_INSIGHTS_PER_QUERY", 3)

        stub = MagicMock()
        mock_get_mem.return_value = stub

        mem1 = MagicMock()
        mem1.summary = "Relevant insight"
        mem1.key_topics = ["unrelated"]
        mem1.metadata = _make_struct({"intent": "price_check"})

        mem2 = MagicMock()
        mem2.summary = "Other insight"
        mem2.key_topics = ["other"]
        mem2.metadata = _make_struct({"intent": "warranty_question"})

        stub.GetEpisodicMemories.return_value = MagicMock(memories=[mem1, mem2])

        result = _get_reflexion_insights("cust-1", "price_check", "how much")
        assert "Relevant insight" in result

    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_topic_filter(self, mock_get_mem, monkeypatch):
        monkeypatch.setattr("shared.config.Config.REFLEXION_ENABLED", True)
        monkeypatch.setattr("shared.config.Config.REFLEXION_MAX_INSIGHTS_PER_QUERY", 3)

        stub = MagicMock()
        mock_get_mem.return_value = stub

        mem = MagicMock()
        mem.summary = "Topic-matched insight"
        mem.key_topics = ["warranty"]
        mem.metadata = _make_struct({"intent": "other"})

        stub.GetEpisodicMemories.return_value = MagicMock(memories=[mem])

        result = _get_reflexion_insights("cust-1", "general", "what about warranty")
        assert "Topic-matched insight" in result

    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_fallback_to_recent(self, mock_get_mem, monkeypatch):
        monkeypatch.setattr("shared.config.Config.REFLEXION_ENABLED", True)
        monkeypatch.setattr("shared.config.Config.REFLEXION_MAX_INSIGHTS_PER_QUERY", 2)

        stub = MagicMock()
        mock_get_mem.return_value = stub

        mem = MagicMock()
        mem.summary = "Fallback insight"
        mem.key_topics = ["xyz"]
        mem.metadata = _make_struct({"intent": "abc"})

        stub.GetEpisodicMemories.return_value = MagicMock(memories=[mem])

        result = _get_reflexion_insights("cust-1", "none", "unrelated query")
        assert "Fallback insight" in result

    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_empty_memories(self, mock_get_mem, monkeypatch):
        monkeypatch.setattr("shared.config.Config.REFLEXION_ENABLED", True)

        stub = MagicMock()
        mock_get_mem.return_value = stub
        stub.GetEpisodicMemories.return_value = MagicMock(memories=[])

        result = _get_reflexion_insights("cust-1", "product_inquiry", "test")
        assert result == ""

    def test_disabled_returns_empty(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.REFLEXION_ENABLED", False)
        result = _get_reflexion_insights("cust-1", "product_inquiry", "test")
        assert result == ""


class TestStoreReflexionNode:
    """Tests for store_reflexion node."""

    def test_below_threshold_triggers_store(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.REFLEXION_ENABLED", True)
        monkeypatch.setattr("shared.config.Config.REFLEXION_INSIGHT_THRESHOLD", 0.7)

        with patch("agent_service.services.grpc_clients.get_llm_stub") as mock_llm, \
             patch("agent_service.services.grpc_clients.get_memory_stub") as mock_mem:
            llm_stub = MagicMock()
            mock_llm.return_value = llm_stub
            llm_stub.GenerateAnswer.return_value = MagicMock(
                completion=json.dumps({
                    "query_pattern": "price query",
                    "failure_reason": "Missing details",
                    "suggested_improvement": "Include product name",
                    "key_topics": ["price"],
                })
            )
            mem_stub = MagicMock()
            mock_mem.return_value = mem_stub

            state = {
                "session_id": "sess-1",
                "customer_id": "cust-1",
                "query": "how much?",
                "intent": "price_check",
                "tools_used": ["price_lookup"],
                "last_evaluation": {"issues": ["incomplete"]},
                "reflection_score": 0.4,
                "refined_score": 0.8,
                "framed_response": {"text": "response text"},
            }
            result = store_reflexion(state)
            events = result.get("events_buffer", [])
            assert len(events) == 1
            assert events[0]["type"] == "reflexion_learning"
            mem_stub.StoreEpisodicMemory.assert_called_once()

    def test_above_threshold_skips(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.REFLEXION_ENABLED", True)
        monkeypatch.setattr("shared.config.Config.REFLEXION_INSIGHT_THRESHOLD", 0.7)

        state = {
            "session_id": "sess-1",
            "customer_id": "cust-1",
            "query": "q",
            "intent": "intent",
            "tools_used": [],
            "last_evaluation": {},
            "reflection_score": 0.8,
            "refined_score": 0.9,
        }
        result = store_reflexion(state)
        assert result == {}

    def test_disabled_returns_empty(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.REFLEXION_ENABLED", False)
        state = {
            "session_id": "sess-1",
            "customer_id": "cust-1",
            "query": "q",
            "intent": "intent",
            "tools_used": [],
            "last_evaluation": {},
            "reflection_score": 0.3,
            "refined_score": 0.5,
        }
        result = store_reflexion(state)
        assert result == {}
