"""Tests for agent_service reflection — evaluate, refine, and the reflection node."""

import json
from unittest.mock import patch, MagicMock

import pytest

from agent_service.services.llm_client import evaluate_response, refine_response
from agent_service.graph.nodes.reflection import run_reflection


@pytest.fixture
def mock_llm_stub():
    stub = MagicMock()
    return stub


class TestRunReflectionNode:
    """Tests for run_reflection node function."""

    @patch("agent_service.services.grpc_clients.get_llm_stub")
    def test_high_score_stops_immediately(self, mock_get_llm, monkeypatch):
        monkeypatch.setattr("shared.config.Config.REFLECTION_ENABLED", True)
        monkeypatch.setattr("shared.config.Config.REFLECTION_QUALITY_THRESHOLD", 0.75)

        stub = MagicMock()
        mock_get_llm.return_value = stub
        stub.GenerateAnswer.return_value = MagicMock(
            completion=json.dumps({
                "completeness": 0.9, "accuracy": 0.9, "relevance": 0.9,
                "clarity": 0.9, "actionability": 0.9,
                "overall_score": 0.9, "issues": [], "suggestions": [],
                "needs_refinement": False,
            })
        )

        state = {
            "query": "price?",
            "framed_response": {"text": "The widget costs $299.", "confidence": 0.8, "sources": []},
            "tools_used": ["price_lookup"],
            "react_steps": [],
            "memory_context": "context",
        }
        result = run_reflection(state)
        assert result.get("reflection_score") == 0.9
        # Should not have refining events (only evaluating + critique)
        event_types = [e["type"] for e in result.get("events_buffer", [])]
        assert "reflection_refining" not in event_types

    @patch("agent_service.services.grpc_clients.get_llm_stub")
    def test_low_score_triggers_refine(self, mock_get_llm, monkeypatch):
        monkeypatch.setattr("shared.config.Config.REFLECTION_ENABLED", True)
        monkeypatch.setattr("shared.config.Config.REFLECTION_QUALITY_THRESHOLD", 0.75)
        monkeypatch.setattr("shared.config.Config.REFLECTION_MAX_ITERATIONS", 2)

        stub = MagicMock()
        mock_get_llm.return_value = stub

        stub.GenerateAnswer.side_effect = [
            MagicMock(completion=json.dumps({
                "overall_score": 0.4, "issues": ["Incomplete info"],
                "suggestions": ["Add price details"], "needs_refinement": True,
                "completeness": 0.4, "accuracy": 0.5, "relevance": 0.6,
                "clarity": 0.5, "actionability": 0.3,
            })),
            MagicMock(completion=json.dumps({
                "text": "Improved response with more details.",
                "confidence": 0.85, "sources": ["UltraWidget"],
            })),
            MagicMock(completion=json.dumps({
                "overall_score": 0.85, "issues": [], "suggestions": [],
                "needs_refinement": False,
                "completeness": 0.9, "accuracy": 0.9, "relevance": 0.8,
                "clarity": 0.8, "actionability": 0.8,
            })),
        ]

        state = {
            "query": "query",
            "framed_response": {"text": "Widget info.", "confidence": 0.5, "sources": []},
            "tools_used": ["product_search"],
            "react_steps": [],
            "memory_context": "context",
        }
        result = run_reflection(state)
        assert result.get("reflection_score") == 0.4
        assert result["framed_response"]["text"] == "Improved response with more details."
        event_types = [e["type"] for e in result.get("events_buffer", [])]
        assert "reflection_refining" in event_types

    @patch("agent_service.services.grpc_clients.get_llm_stub")
    def test_no_refinement_flag_stops(self, mock_get_llm, monkeypatch):
        monkeypatch.setattr("shared.config.Config.REFLECTION_ENABLED", True)
        monkeypatch.setattr("shared.config.Config.REFLECTION_QUALITY_THRESHOLD", 0.9)

        stub = MagicMock()
        mock_get_llm.return_value = stub

        stub.GenerateAnswer.return_value = MagicMock(
            completion=json.dumps({
                "overall_score": 0.6, "issues": ["Minor"],
                "suggestions": [], "needs_refinement": False,
                "completeness": 0.6, "accuracy": 0.7, "relevance": 0.6,
                "clarity": 0.7, "actionability": 0.5,
            })
        )

        state = {
            "query": "q",
            "framed_response": {"text": "Okay.", "confidence": 0.6, "sources": []},
            "tools_used": [],
            "react_steps": [],
            "memory_context": "ctx",
        }
        result = run_reflection(state)
        event_types = [e["type"] for e in result.get("events_buffer", [])]
        assert "reflection_refining" not in event_types

    def test_disabled_returns_empty(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.REFLECTION_ENABLED", False)
        state = {
            "query": "q",
            "framed_response": {"text": "Good.", "confidence": 0.8, "sources": []},
            "tools_used": [],
            "react_steps": [],
            "memory_context": "ctx",
        }
        result = run_reflection(state)
        assert result == {}


class TestEvaluateResponse:
    """Tests for evaluate_response directly."""

    @patch("agent_service.services.grpc_clients.get_llm_stub")
    def test_valid_evaluation(self, mock_get_llm):
        stub = MagicMock()
        mock_get_llm.return_value = stub
        stub.GenerateAnswer.return_value = MagicMock(
            completion=json.dumps({
                "completeness": 0.8, "accuracy": 0.9, "relevance": 0.7,
                "clarity": 0.8, "actionability": 0.6,
                "overall_score": 0.76, "issues": ["Minor"], "suggestions": ["Improve"],
                "needs_refinement": True,
            })
        )

        result = evaluate_response("query", "response text", ["tool1"], 2, "context")
        assert result["overall_score"] == 0.76
        assert result["needs_refinement"] is True

    @patch("agent_service.services.grpc_clients.get_llm_stub")
    def test_parse_failure_returns_high_score(self, mock_get_llm):
        stub = MagicMock()
        mock_get_llm.return_value = stub
        stub.GenerateAnswer.return_value = MagicMock(completion="not json")

        result = evaluate_response("q", "r", [], 0, "ctx")
        assert result["overall_score"] == 0.8
        assert result["needs_refinement"] is False


class TestRefineResponse:
    """Tests for refine_response directly."""

    @patch("agent_service.services.grpc_clients.get_llm_stub")
    def test_valid_refinement(self, mock_get_llm):
        stub = MagicMock()
        mock_get_llm.return_value = stub
        stub.GenerateAnswer.return_value = MagicMock(
            completion=json.dumps({
                "text": "Improved response.", "confidence": 0.85, "sources": ["Widget"],
            })
        )

        evaluation = {"overall_score": 0.4, "issues": ["Incomplete"], "suggestions": ["Add detail"]}
        result = refine_response("query", "original", ["tool"], evaluation, "observations")
        assert result["text"] == "Improved response."
        assert result["confidence"] == 0.85

    @patch("agent_service.services.grpc_clients.get_llm_stub")
    def test_parse_failure_returns_none(self, mock_get_llm):
        stub = MagicMock()
        mock_get_llm.return_value = stub
        stub.GenerateAnswer.return_value = MagicMock(completion="invalid json response")

        result = refine_response("q", "r", [], {}, "obs")
        assert result is None
