"""Tests for query_rewriter node — pronoun resolution, disabled flag, error handling."""

from unittest.mock import patch, MagicMock

import pytest

from agent_service.graph.nodes.query_rewriter import rewrite_query_node


def _make_state(query="How much does it cost?", history_turns=None):
    return {
        "query": query,
        "history_turns": history_turns or [],
    }


class TestRewriteQueryNode:

    def test_disabled_returns_empty(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.QUERY_REWRITE_ENABLED", False)
        result = rewrite_query_node(_make_state(history_turns=[MagicMock()]))
        assert result == {}

    def test_no_history_returns_empty(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.QUERY_REWRITE_ENABLED", True)
        result = rewrite_query_node(_make_state(history_turns=[]))
        assert result == {}

    @patch("agent_service.graph.nodes.query_rewriter.rewrite_query")
    def test_query_rewritten(self, mock_rewrite, monkeypatch):
        monkeypatch.setattr("shared.config.Config.QUERY_REWRITE_ENABLED", True)
        mock_rewrite.return_value = "How much does the RoboCleaner 3120 cost?"

        turns = [MagicMock()]
        result = rewrite_query_node(_make_state(history_turns=turns))

        assert result["query"] == "How much does the RoboCleaner 3120 cost?"
        mock_rewrite.assert_called_once_with("How much does it cost?", turns)

    @patch("agent_service.graph.nodes.query_rewriter.rewrite_query")
    def test_unchanged_query_still_returned(self, mock_rewrite, monkeypatch):
        monkeypatch.setattr("shared.config.Config.QUERY_REWRITE_ENABLED", True)
        mock_rewrite.return_value = "How much does it cost?"

        result = rewrite_query_node(_make_state(history_turns=[MagicMock()]))

        # Even if unchanged, query is returned in state update
        assert result["query"] == "How much does it cost?"

    @patch("agent_service.graph.nodes.query_rewriter.rewrite_query")
    def test_rewrite_failure_returns_empty(self, mock_rewrite, monkeypatch):
        monkeypatch.setattr("shared.config.Config.QUERY_REWRITE_ENABLED", True)
        mock_rewrite.side_effect = Exception("LLM service down")

        result = rewrite_query_node(_make_state(history_turns=[MagicMock()]))

        assert result == {}
