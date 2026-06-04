"""Query rewriter node — LLM pronoun resolution via llm_service gRPC."""

from shared.config import Config
from shared.logging_config import setup_logging

from agent_service.services.llm_client import rewrite_query
from agent_service.graph.state import AgentState

log = setup_logging("agent_service.query_rewriter")


def rewrite_query_node(state: AgentState) -> dict:
    """Resolve pronouns/references using LLM before downstream processing."""
    if not Config.QUERY_REWRITE_ENABLED:
        return {}

    history_turns = state.get("history_turns", [])
    if not history_turns:
        return {}

    query = state["query"]
    try:
        rewritten = rewrite_query(query, history_turns)
        if rewritten != query:
            log.info("query_rewritten", original=query, rewritten=rewritten)
        return {"query": rewritten}
    except Exception as e:
        log.warning("query_rewrite_failed", error=str(e))
        return {}
