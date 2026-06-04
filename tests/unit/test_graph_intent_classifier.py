"""Tests for intent_classifier node — LLM intent classification and field extraction."""

from unittest.mock import patch, MagicMock

import pytest

from agent_service.graph.nodes.intent_classifier import classify_intent_node


def _make_state(query="Tell me about RoboCleaner", **overrides):
    base = {
        "query": query,
        "memory_context": "No previous conversation.",
        "previous_intent": "",
        "previous_entities": "",
    }
    base.update(overrides)
    return base


class TestClassifyIntentNode:

    @patch("agent_service.graph.nodes.intent_classifier.classify_intent")
    def test_normal_classification(self, mock_classify):
        mock_classify.return_value = {
            "intent": "product_inquiry",
            "confidence": 0.92,
            "domain_relevance": 0.95,
            "entities": ["RoboCleaner"],
            "needs_clarification": False,
        }

        result = classify_intent_node(_make_state())

        assert result["intent"] == "product_inquiry"
        assert result["confidence"] == 0.92
        assert result["domain_relevance"] == 0.95
        assert result["intent_result"]["entities"] == ["RoboCleaner"]

    @patch("agent_service.graph.nodes.intent_classifier.classify_intent")
    def test_missing_intent_defaults_to_general_question(self, mock_classify):
        mock_classify.return_value = {"confidence": 0.5, "domain_relevance": 0.5}

        result = classify_intent_node(_make_state())

        assert result["intent"] == "general_question"

    @patch("agent_service.graph.nodes.intent_classifier.classify_intent")
    def test_missing_confidence_defaults_to_half(self, mock_classify):
        mock_classify.return_value = {"intent": "product_inquiry"}

        result = classify_intent_node(_make_state())

        assert result["confidence"] == 0.5
        assert result["domain_relevance"] == 0.5

    @patch("agent_service.graph.nodes.intent_classifier.classify_intent")
    def test_passes_previous_intent_and_entities(self, mock_classify):
        mock_classify.return_value = {"intent": "follow_up", "confidence": 0.8, "domain_relevance": 0.9}

        state = _make_state(previous_intent="product_inquiry", previous_entities="warranty_check")
        classify_intent_node(state)

        mock_classify.assert_called_once_with(
            "Tell me about RoboCleaner",
            "No previous conversation.",
            previous_intent="product_inquiry",
            previous_entities="warranty_check",
        )

    @patch("agent_service.graph.nodes.intent_classifier.classify_intent")
    def test_out_of_scope_classification(self, mock_classify):
        mock_classify.return_value = {
            "intent": "out_of_scope",
            "confidence": 0.95,
            "domain_relevance": 0.1,
        }

        result = classify_intent_node(_make_state(query="Play me a song"))

        assert result["intent"] == "out_of_scope"
        assert result["domain_relevance"] == 0.1

    @patch("agent_service.graph.nodes.intent_classifier.classify_intent")
    def test_empty_dict_response(self, mock_classify):
        """If classify_intent returns an empty dict, all fields get defaults."""
        mock_classify.return_value = {}

        result = classify_intent_node(_make_state())

        assert result["intent"] == "general_question"
        assert result["confidence"] == 0.5
        assert result["domain_relevance"] == 0.5
        assert result["intent_result"] == {}

    @patch("agent_service.graph.nodes.intent_classifier.classify_intent")
    def test_session_query_classification(self, mock_classify):
        mock_classify.return_value = {
            "intent": "session_query",
            "confidence": 0.9,
            "domain_relevance": 0.5,
        }

        result = classify_intent_node(_make_state(query="What have I asked so far?"))

        assert result["intent"] == "session_query"

    @patch("agent_service.graph.nodes.intent_classifier.classify_intent")
    def test_clarification_needed(self, mock_classify):
        mock_classify.return_value = {
            "intent": "product_inquiry",
            "confidence": 0.4,
            "domain_relevance": 0.7,
            "needs_clarification": True,
            "clarification_question": "Which product are you interested in?",
        }

        result = classify_intent_node(_make_state(query="Tell me about cleaning"))

        assert result["intent_result"]["needs_clarification"] is True
        assert result["confidence"] == 0.4
