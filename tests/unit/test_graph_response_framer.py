"""Tests for response_framer node — LLM response polishing, fallback on error/empty answer."""

from unittest.mock import patch, MagicMock

import pytest

from agent_service.graph.nodes.response_framer import frame_response_node


def _make_state(**overrides):
    base = {
        "query": "What is the warranty?",
        "final_answer": "The warranty is 6 months.",
        "tools_used": ["warranty_check"],
        "react_steps": [{"iteration": 1, "thought": "checking"}],
        "memory_context": "No previous conversation.",
    }
    base.update(overrides)
    return base


class TestFrameResponseNode:

    @patch("agent_service.graph.nodes.response_framer.frame_response")
    def test_normal_framing(self, mock_frame):
        mock_frame.return_value = {
            "text": "The UltraWasher has a 6-month warranty.",
            "confidence": 0.88,
            "sources": ["warranty_check"],
        }

        result = frame_response_node(_make_state())

        assert result["framed_response"]["text"] == "The UltraWasher has a 6-month warranty."
        assert result["framed_response"]["confidence"] == 0.88
        mock_frame.assert_called_once_with(
            "What is the warranty?",
            "The warranty is 6 months.",
            ["warranty_check"],
            1,
            memory_context="No previous conversation.",
        )

    @patch("agent_service.graph.nodes.response_framer.frame_response")
    def test_empty_final_answer_returns_fallback(self, mock_frame):
        result = frame_response_node(_make_state(final_answer=""))

        assert result["framed_response"]["confidence"] == 0.3
        assert "couldn't find" in result["framed_response"]["text"]
        mock_frame.assert_not_called()

    @patch("agent_service.graph.nodes.response_framer.frame_response")
    def test_none_final_answer_returns_fallback(self, mock_frame):
        result = frame_response_node(_make_state(final_answer=None))

        assert result["framed_response"]["confidence"] == 0.3
        mock_frame.assert_not_called()

    @patch("agent_service.graph.nodes.response_framer.frame_response")
    def test_missing_final_answer_returns_fallback(self, mock_frame):
        state = {
            "query": "test",
            "tools_used": [],
            "react_steps": [],
            "memory_context": "ctx",
        }
        result = frame_response_node(state)

        assert result["framed_response"]["confidence"] == 0.3

    @patch("agent_service.graph.nodes.response_framer.frame_response")
    def test_llm_failure_returns_raw_answer(self, mock_frame):
        mock_frame.side_effect = Exception("LLM service down")

        result = frame_response_node(_make_state())

        assert result["framed_response"]["text"] == "The warranty is 6 months."
        assert result["framed_response"]["confidence"] == 0.7
        assert result["framed_response"]["sources"] == []

    @patch("agent_service.graph.nodes.response_framer.frame_response")
    def test_empty_tools_and_steps(self, mock_frame):
        mock_frame.return_value = {"text": "Framed.", "confidence": 0.8, "sources": []}

        result = frame_response_node(_make_state(tools_used=[], react_steps=[]))

        mock_frame.assert_called_once_with(
            "What is the warranty?",
            "The warranty is 6 months.",
            [],
            0,
            memory_context="No previous conversation.",
        )
