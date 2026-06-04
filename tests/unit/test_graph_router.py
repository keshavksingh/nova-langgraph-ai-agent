"""Tests for graph routing functions — route_after_guardrails, route_after_intent, route_after_planning."""

import pytest

from agent_service.graph.nodes.router import (
    route_after_guardrails,
    route_after_intent,
    route_after_planning,
)


# ── route_after_guardrails ──────────────────────────────────────────────


class TestRouteAfterGuardrails:

    def test_safe_input_continues(self):
        state = {"input_guardrail_safe": True}
        assert route_after_guardrails(state) == "continue"

    def test_unsafe_input_blocked(self):
        state = {"input_guardrail_safe": False}
        assert route_after_guardrails(state) == "blocked"

    def test_missing_field_defaults_to_blocked(self):
        """When input_guardrail_safe is absent, default is False → blocked."""
        state = {}
        assert route_after_guardrails(state) == "blocked"

    def test_none_value_treated_as_blocked(self):
        state = {"input_guardrail_safe": None}
        assert route_after_guardrails(state) == "blocked"


# ── route_after_intent ──────────────────────────────────────────────────


class TestRouteAfterIntent:

    def test_session_query_routes_directly(self):
        state = {"intent": "session_query", "confidence": 0.9, "domain_relevance": 0.9, "intent_result": {}}
        assert route_after_intent(state) == "session_query"

    def test_low_domain_relevance_routes_out_of_scope(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.DOMAIN_RELEVANCE_THRESHOLD", 0.5)
        state = {"intent": "product_inquiry", "confidence": 0.9, "domain_relevance": 0.3, "intent_result": {}}
        assert route_after_intent(state) == "out_of_scope"

    def test_domain_relevance_at_threshold_continues(self, monkeypatch):
        """Boundary: domain_relevance == threshold should NOT route to out_of_scope (< not <=)."""
        monkeypatch.setattr("shared.config.Config.DOMAIN_RELEVANCE_THRESHOLD", 0.5)
        state = {"intent": "product_inquiry", "confidence": 0.9, "domain_relevance": 0.5, "intent_result": {}}
        assert route_after_intent(state) == "planning"

    def test_domain_relevance_just_below_threshold(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.DOMAIN_RELEVANCE_THRESHOLD", 0.5)
        state = {"intent": "product_inquiry", "confidence": 0.9, "domain_relevance": 0.49, "intent_result": {}}
        assert route_after_intent(state) == "out_of_scope"

    def test_needs_clarification_with_low_confidence(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.DOMAIN_RELEVANCE_THRESHOLD", 0.5)
        monkeypatch.setattr("shared.config.Config.INTENT_CONFIDENCE_THRESHOLD", 0.8)
        state = {
            "intent": "product_inquiry",
            "confidence": 0.5,
            "domain_relevance": 0.7,
            "intent_result": {"needs_clarification": True},
        }
        assert route_after_intent(state) == "clarification"

    def test_follow_up_never_triggers_clarification(self, monkeypatch):
        """follow_up intent must bypass clarification even with low confidence."""
        monkeypatch.setattr("shared.config.Config.DOMAIN_RELEVANCE_THRESHOLD", 0.5)
        monkeypatch.setattr("shared.config.Config.INTENT_CONFIDENCE_THRESHOLD", 0.8)
        state = {
            "intent": "follow_up",
            "confidence": 0.3,
            "domain_relevance": 0.7,
            "intent_result": {"needs_clarification": True},
        }
        assert route_after_intent(state) == "planning"

    def test_high_confidence_skips_clarification(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.DOMAIN_RELEVANCE_THRESHOLD", 0.5)
        monkeypatch.setattr("shared.config.Config.INTENT_CONFIDENCE_THRESHOLD", 0.8)
        state = {
            "intent": "product_inquiry",
            "confidence": 0.85,
            "domain_relevance": 0.9,
            "intent_result": {"needs_clarification": True},
        }
        assert route_after_intent(state) == "planning"

    def test_needs_clarification_false_skips_clarification(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.DOMAIN_RELEVANCE_THRESHOLD", 0.5)
        monkeypatch.setattr("shared.config.Config.INTENT_CONFIDENCE_THRESHOLD", 0.8)
        state = {
            "intent": "product_inquiry",
            "confidence": 0.5,
            "domain_relevance": 0.9,
            "intent_result": {"needs_clarification": False},
        }
        assert route_after_intent(state) == "planning"

    def test_missing_fields_use_defaults(self, monkeypatch):
        """When intent, confidence, domain_relevance are absent, defaults apply."""
        monkeypatch.setattr("shared.config.Config.DOMAIN_RELEVANCE_THRESHOLD", 0.5)
        state = {}
        # Defaults: intent="general_question", confidence=0.5, domain_relevance=0.5
        # domain_relevance (0.5) is NOT < 0.5, so not out_of_scope
        # needs_clarification defaults to empty dict → no clarification
        assert route_after_intent(state) == "planning"

    def test_session_query_takes_priority_over_low_relevance(self, monkeypatch):
        """session_query is checked before domain_relevance threshold."""
        monkeypatch.setattr("shared.config.Config.DOMAIN_RELEVANCE_THRESHOLD", 0.5)
        state = {"intent": "session_query", "confidence": 0.1, "domain_relevance": 0.1, "intent_result": {}}
        assert route_after_intent(state) == "session_query"

    def test_empty_intent_result(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.DOMAIN_RELEVANCE_THRESHOLD", 0.5)
        monkeypatch.setattr("shared.config.Config.INTENT_CONFIDENCE_THRESHOLD", 0.8)
        state = {"intent": "comparison", "confidence": 0.3, "domain_relevance": 0.8, "intent_result": {}}
        # needs_clarification is missing → .get returns None → falsy → skip clarification
        assert route_after_intent(state) == "planning"

    def test_none_intent_result_in_state(self, monkeypatch):
        """When intent_result key is absent from state, defaults to empty dict — no crash."""
        monkeypatch.setattr("shared.config.Config.DOMAIN_RELEVANCE_THRESHOLD", 0.5)
        # Omit intent_result entirely — state.get("intent_result", {}) returns {}
        state = {"intent": "product_inquiry", "confidence": 0.9, "domain_relevance": 0.9}
        assert route_after_intent(state) == "planning"


# ── route_after_planning ────────────────────────────────────────────────


class TestRouteAfterPlanning:

    def test_error_state_routes_to_simple_intent(self):
        state = {"intent": "product_inquiry", "error": "Tool service down"}
        assert route_after_planning(state) == "simple_intent"

    def test_general_question_routes_to_simple_intent(self):
        state = {"intent": "general_question", "error": None, "plan": None}
        assert route_after_planning(state) == "simple_intent"

    def test_out_of_scope_routes_to_simple_intent(self):
        state = {"intent": "out_of_scope", "error": None, "plan": None}
        assert route_after_planning(state) == "simple_intent"

    def test_multi_agent_when_enabled_and_plan_requires(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.MULTI_AGENT_ENABLED", True)
        state = {
            "intent": "comparison",
            "error": None,
            "plan": {
                "needs_multi_agent": True,
                "specialist_agents": ["warranty_specialist", "comparison_specialist"],
            },
        }
        assert route_after_planning(state) == "multi_agent"

    def test_multi_agent_disabled_falls_to_react(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.MULTI_AGENT_ENABLED", False)
        state = {
            "intent": "comparison",
            "error": None,
            "plan": {
                "needs_multi_agent": True,
                "specialist_agents": ["warranty_specialist"],
            },
        }
        assert route_after_planning(state) == "react_loop"

    def test_plan_without_multi_agent_flag_routes_react(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.MULTI_AGENT_ENABLED", True)
        state = {
            "intent": "product_inquiry",
            "error": None,
            "plan": {"needs_multi_agent": False, "specialist_agents": []},
        }
        assert route_after_planning(state) == "react_loop"

    def test_no_plan_routes_react(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.MULTI_AGENT_ENABLED", True)
        state = {"intent": "product_inquiry", "error": None, "plan": None}
        assert route_after_planning(state) == "react_loop"

    def test_plan_with_empty_specialist_agents_routes_react(self, monkeypatch):
        monkeypatch.setattr("shared.config.Config.MULTI_AGENT_ENABLED", True)
        state = {
            "intent": "comparison",
            "error": None,
            "plan": {"needs_multi_agent": True, "specialist_agents": []},
        }
        # Empty specialist_agents list is falsy → react_loop
        assert route_after_planning(state) == "react_loop"

    def test_missing_intent_defaults_to_general_question(self):
        state = {"error": None, "plan": None}
        # Default intent = "general_question" → simple_intent
        assert route_after_planning(state) == "simple_intent"

    def test_error_takes_priority_over_intent(self):
        """Error state should route to simple_intent even for product_inquiry."""
        state = {"intent": "product_inquiry", "error": "something broke", "plan": None}
        assert route_after_planning(state) == "simple_intent"
