"""Tests for terminal nodes — session_query, out_of_scope, simple_intent, clarification.

Terminal nodes are self-contained: they stream responses, store conversation turns,
generate recommendations, and emit response_complete — routing directly to END.
"""

import json
from unittest.mock import patch, MagicMock

import pytest

from agent_service.graph.nodes.session_query import handle_session_query
from agent_service.graph.nodes.out_of_scope import handle_out_of_scope
from agent_service.graph.nodes.simple_intent import handle_simple_intent
from agent_service.graph.nodes.clarification import handle_clarification


def _make_state(**overrides):
    base = {
        "session_id": "sess-1",
        "customer_id": "cust-1",
        "query": "test query",
        "intent": "general_question",
        "confidence": 0.9,
        "memory_context": "No previous conversation.",
        "history_turns": [],
        "intent_result": {},
    }
    base.update(overrides)
    return base


def _mock_turn(role, content):
    t = MagicMock()
    t.role = role
    t.content = content
    return t


# ── handle_session_query ────────────────────────────────────────────────


class TestHandleSessionQuery:

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_no_history(self, mock_mem, mock_rec, monkeypatch):
        monkeypatch.setattr("shared.config.Config.GUARDRAILS_ENABLED", False)
        mock_mem.return_value = MagicMock()
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=[]))
        )

        result = handle_session_query(_make_state(history_turns=[]))

        assert "haven't asked" in result["framed_response"]["text"]
        assert result["framed_response"]["confidence"] == 1.0
        event_types = [e["type"] for e in result["events_buffer"]]
        assert "token" in event_types
        assert "response_complete" in event_types

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_with_user_history(self, mock_mem, mock_rec, monkeypatch):
        monkeypatch.setattr("shared.config.Config.GUARDRAILS_ENABLED", False)
        mock_mem.return_value = MagicMock()
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=[]))
        )

        turns = [
            _mock_turn("user", "What is RoboCleaner?"),
            _mock_turn("assistant", "RoboCleaner is..."),
            _mock_turn("user", "What about the price?"),
        ]
        result = handle_session_query(_make_state(history_turns=turns))

        text = result["framed_response"]["text"]
        assert "1. What is RoboCleaner?" in text
        assert "2. What about the price?" in text

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_only_assistant_turns(self, mock_mem, mock_rec, monkeypatch):
        monkeypatch.setattr("shared.config.Config.GUARDRAILS_ENABLED", False)
        mock_mem.return_value = MagicMock()
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=[]))
        )

        turns = [_mock_turn("assistant", "Hello! How can I help?")]
        result = handle_session_query(_make_state(history_turns=turns))

        assert "don't see any previous questions" in result["framed_response"]["text"]

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_memory_store_failure_continues(self, mock_mem, mock_rec, monkeypatch):
        monkeypatch.setattr("shared.config.Config.GUARDRAILS_ENABLED", False)
        stub = MagicMock()
        stub.AddConversationTurn.side_effect = Exception("Write failed")
        mock_mem.return_value = stub
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=[]))
        )

        result = handle_session_query(_make_state(history_turns=[]))

        # Should not raise
        assert "events_buffer" in result

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_rec_failure_continues(self, mock_mem, mock_rec, monkeypatch):
        monkeypatch.setattr("shared.config.Config.GUARDRAILS_ENABLED", False)
        mock_mem.return_value = MagicMock()
        rec_stub = MagicMock()
        rec_stub.GetFollowUpRecommendations.side_effect = Exception("Rec down")
        mock_rec.return_value = rec_stub

        result = handle_session_query(_make_state(history_turns=[]))

        assert result["recommendations"] == []

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_response_complete_payload_structure(self, mock_mem, mock_rec, monkeypatch):
        monkeypatch.setattr("shared.config.Config.GUARDRAILS_ENABLED", False)
        mock_mem.return_value = MagicMock()
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=["Try X"]))
        )

        result = handle_session_query(_make_state(history_turns=[]))

        complete_events = [e for e in result["events_buffer"] if e["type"] == "response_complete"]
        assert len(complete_events) == 1
        payload = json.loads(complete_events[0]["payload"])
        assert payload["response"]["confidence"] == 1.0
        assert payload["response"]["tools_used"] == []
        assert payload["response"]["reasoning_steps"] == 0


# ── handle_out_of_scope ─────────────────────────────────────────────────


class TestHandleOutOfScope:

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_returns_out_of_scope_message(self, mock_mem, mock_rec, monkeypatch):
        monkeypatch.setattr("shared.config.Config.GUARDRAILS_ENABLED", False)
        mock_mem.return_value = MagicMock()
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=[]))
        )

        result = handle_out_of_scope(_make_state(query="Play me a song"))

        assert result["framed_response"]["confidence"] == 0.5
        event_types = [e["type"] for e in result["events_buffer"]]
        assert "token" in event_types
        assert "response_complete" in event_types

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_stores_turn_with_out_of_scope_intent(self, mock_mem, mock_rec, monkeypatch):
        monkeypatch.setattr("shared.config.Config.GUARDRAILS_ENABLED", False)
        stub = MagicMock()
        mock_mem.return_value = stub
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=[]))
        )

        handle_out_of_scope(_make_state())

        call_args = stub.AddConversationTurn.call_args
        assert call_args[0][0].intent == "out_of_scope"

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_memory_failure_continues(self, mock_mem, mock_rec, monkeypatch):
        monkeypatch.setattr("shared.config.Config.GUARDRAILS_ENABLED", False)
        stub = MagicMock()
        stub.AddConversationTurn.side_effect = Exception("Down")
        mock_mem.return_value = stub
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=[]))
        )

        result = handle_out_of_scope(_make_state())
        assert "events_buffer" in result


# ── handle_simple_intent ────────────────────────────────────────────────


class TestHandleSimpleIntent:

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    @patch("agent_service.graph.nodes.simple_intent.generate_simple_response")
    def test_general_question_calls_llm(self, mock_gen, mock_mem, mock_rec, monkeypatch):
        monkeypatch.setattr("shared.config.Config.GUARDRAILS_ENABLED", False)
        mock_gen.return_value = "I'm Nova, your product assistant!"
        mock_mem.return_value = MagicMock()
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=[]))
        )

        result = handle_simple_intent(_make_state(intent="general_question"))

        mock_gen.assert_called_once()
        assert result["framed_response"]["text"] == "I'm Nova, your product assistant!"
        assert result["framed_response"]["confidence"] == 0.9

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_out_of_scope_intent_uses_static_message(self, mock_mem, mock_rec, monkeypatch):
        monkeypatch.setattr("shared.config.Config.GUARDRAILS_ENABLED", False)
        mock_mem.return_value = MagicMock()
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=[]))
        )

        result = handle_simple_intent(_make_state(intent="out_of_scope"))

        assert result["framed_response"]["confidence"] == 0.5

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    @patch("agent_service.graph.nodes.simple_intent.generate_simple_response")
    def test_llm_failure_returns_fallback(self, mock_gen, mock_mem, mock_rec, monkeypatch):
        monkeypatch.setattr("shared.config.Config.GUARDRAILS_ENABLED", False)
        mock_gen.side_effect = Exception("LLM timeout")
        mock_mem.return_value = MagicMock()
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=[]))
        )

        result = handle_simple_intent(_make_state(intent="general_question"))

        assert "temporary issue" in result["framed_response"]["text"]

    @patch("agent_service.services.grpc_clients.get_rec_stub")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    @patch("agent_service.graph.nodes.simple_intent.generate_simple_response")
    def test_response_complete_confidence_differs_by_intent(self, mock_gen, mock_mem, mock_rec, monkeypatch):
        monkeypatch.setattr("shared.config.Config.GUARDRAILS_ENABLED", False)
        mock_gen.return_value = "Hello!"
        mock_mem.return_value = MagicMock()
        mock_rec.return_value = MagicMock(
            GetFollowUpRecommendations=MagicMock(return_value=MagicMock(suggestions=[]))
        )

        result_general = handle_simple_intent(_make_state(intent="general_question"))
        result_oos = handle_simple_intent(_make_state(intent="out_of_scope"))

        complete_gen = [e for e in result_general["events_buffer"] if e["type"] == "response_complete"]
        complete_oos = [e for e in result_oos["events_buffer"] if e["type"] == "response_complete"]

        assert json.loads(complete_gen[0]["payload"])["response"]["confidence"] == 0.9
        assert json.loads(complete_oos[0]["payload"])["response"]["confidence"] == 0.5


# ── handle_clarification ────────────────────────────────────────────────


class TestHandleClarification:

    @patch("agent_service.graph.nodes.clarification.build_clarification_options")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_emits_clarification_and_response_complete(self, mock_mem, mock_opts, monkeypatch):
        mock_mem.return_value = MagicMock()
        mock_opts.return_value = [
            {"label": "Product inquiry", "value": "product_inquiry"},
            {"label": "Price check", "value": "price_check"},
        ]

        state = _make_state(
            intent_result={
                "needs_clarification": True,
                "clarification_question": "What would you like to know?",
            },
            confidence=0.4,
        )
        result = handle_clarification(state)

        event_types = [e["type"] for e in result["events_buffer"]]
        assert "clarification" in event_types
        assert "response_complete" in event_types

        clar_event = [e for e in result["events_buffer"] if e["type"] == "clarification"][0]
        payload = json.loads(clar_event["payload"])
        assert payload["message"] == "What would you like to know?"
        assert payload["allow_freetext"] is True
        assert len(payload["options"]) == 2

    @patch("agent_service.graph.nodes.clarification.build_clarification_options")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_default_clarification_question(self, mock_mem, mock_opts, monkeypatch):
        mock_mem.return_value = MagicMock()
        mock_opts.return_value = []

        # No clarification_question in intent_result → uses default
        state = _make_state(intent_result={})
        result = handle_clarification(state)

        clar_event = [e for e in result["events_buffer"] if e["type"] == "clarification"][0]
        payload = json.loads(clar_event["payload"])
        assert payload["message"] == "Could you provide more details?"

    @patch("agent_service.graph.nodes.clarification.build_clarification_options")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_memory_store_failure_continues(self, mock_mem, mock_opts, monkeypatch):
        stub = MagicMock()
        stub.AddConversationTurn.side_effect = Exception("Write failed")
        mock_mem.return_value = stub
        mock_opts.return_value = []

        result = handle_clarification(_make_state(intent_result={}))

        # Should not raise
        event_types = [e["type"] for e in result["events_buffer"]]
        assert "clarification" in event_types

    @patch("agent_service.graph.nodes.clarification.build_clarification_options")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_response_complete_requires_clarification_flag(self, mock_mem, mock_opts, monkeypatch):
        mock_mem.return_value = MagicMock()
        mock_opts.return_value = []

        result = handle_clarification(_make_state(intent_result={}))

        complete = [e for e in result["events_buffer"] if e["type"] == "response_complete"][0]
        payload = json.loads(complete["payload"])
        assert payload["requires_clarification"] is True
        assert payload["response"]["reasoning_steps"] == 0
        assert payload["response"]["tools_used"] == []

    @patch("agent_service.graph.nodes.clarification.build_clarification_options")
    @patch("agent_service.services.grpc_clients.get_memory_stub")
    def test_stores_clarification_turn(self, mock_mem, mock_opts, monkeypatch):
        stub = MagicMock()
        mock_mem.return_value = stub
        mock_opts.return_value = []

        handle_clarification(_make_state(intent_result={}, confidence=0.35))

        call_args = stub.AddConversationTurn.call_args
        req = call_args[0][0]
        assert req.role == "assistant"
        assert req.intent == "clarification"
        assert req.confidence == pytest.approx(0.35, abs=1e-4)
