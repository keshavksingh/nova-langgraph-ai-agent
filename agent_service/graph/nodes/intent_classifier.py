"""Intent classifier node — LLM intent classification via llm_service gRPC."""

from shared.logging_config import setup_logging

from agent_service.services.llm_client import classify_intent
from agent_service.graph.state import AgentState

log = setup_logging("agent_service.intent_classifier")


def classify_intent_node(state: AgentState) -> dict:
    """Classify user intent and set routing fields."""
    query = state["query"]
    memory_context = state.get("memory_context", "No previous conversation.")
    previous_intent = state.get("previous_intent", "")
    previous_entities = state.get("previous_entities", "")

    intent_result = classify_intent(
        query, memory_context,
        previous_intent=previous_intent,
        previous_entities=previous_entities,
    )

    intent = intent_result.get("intent", "general_question")
    confidence = intent_result.get("confidence", 0.5)
    domain_relevance = intent_result.get("domain_relevance", 0.5)

    log.info("intent_classified", intent=intent, confidence=confidence,
             domain_relevance=domain_relevance)

    return {
        "intent_result": intent_result,
        "intent": intent,
        "confidence": confidence,
        "domain_relevance": domain_relevance,
    }
