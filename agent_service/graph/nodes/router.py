"""Conditional edge functions for graph routing decisions."""

from shared.config import Config
from agent_service.graph.state import AgentState


def route_after_guardrails(state: AgentState) -> str:
    """Route after input guardrails check."""
    if not state.get("input_guardrail_safe", False):
        return "blocked"
    return "continue"


def route_after_intent(state: AgentState) -> str:
    """Route based on intent classification results."""
    intent = state.get("intent", "general_question")
    confidence = state.get("confidence", 0.5)
    domain_relevance = state.get("domain_relevance", 0.5)
    intent_result = state.get("intent_result", {})

    # Path 0: Session query
    if intent == "session_query":
        return "session_query"

    # Path A: Low domain relevance → out of scope redirect
    if domain_relevance < Config.DOMAIN_RELEVANCE_THRESHOLD:
        return "out_of_scope"

    # Path B: Needs clarification (high domain relevance + low confidence)
    # follow_up intent must NEVER trigger clarification
    if (intent_result.get("needs_clarification")
            and confidence < Config.INTENT_CONFIDENCE_THRESHOLD
            and intent != "follow_up"):
        return "clarification"

    # Path C: Normal processing → planning
    return "planning"


def route_after_planning(state: AgentState) -> str:
    """Route after planning step — simple, multi-agent, or single ReACT."""
    intent = state.get("intent", "general_question")

    # If planner hit an error (e.g. tool service down), fall back to simple response
    if state.get("error"):
        return "simple_intent"

    # Simple intents without tools
    if intent in ("general_question", "out_of_scope"):
        return "simple_intent"

    plan = state.get("plan")
    if (Config.MULTI_AGENT_ENABLED
            and plan
            and plan.get("needs_multi_agent")
            and plan.get("specialist_agents")):
        return "multi_agent"

    return "react_loop"
