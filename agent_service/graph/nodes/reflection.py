"""Reflection node — evaluate-refine loop via llm_service gRPC."""

import json

from shared.config import Config
from shared.logging_config import setup_logging

from agent_service.services.llm_client import evaluate_response, refine_response
from agent_service.graph.state import AgentState

log = setup_logging("agent_service.reflection")


def run_reflection(state: AgentState) -> dict:
    """Orchestrate evaluate -> refine loop. No-op if REFLECTION_ENABLED=false."""
    if not Config.REFLECTION_ENABLED:
        return {}

    framed = state.get("framed_response")
    if not framed:
        return {}

    query = state["query"]
    tools_used = state.get("tools_used", [])
    steps = state.get("react_steps", [])
    memory_context = state.get("memory_context", "No previous conversation.")

    events = []
    current = dict(framed)  # Copy to avoid mutating original
    original_score = None
    last_evaluation = {}

    observations = "\n".join(
        f"- {s.get('action', 'N/A')}: {s.get('observation', 'N/A')[:200]}"
        for s in steps if s.get("observation")
    )

    for i in range(1, Config.REFLECTION_MAX_ITERATIONS + 1):
        current_text = current.get("text", "")

        events.append({
            "type": "reflection_evaluating",
            "payload": json.dumps({"iteration": i, "step": "Evaluating response quality..."}),
        })

        try:
            evaluation = evaluate_response(
                query, current_text, tools_used, len(steps), memory_context
            )
        except Exception as e:
            log.warning("reflection_evaluate_failed", iteration=i, error=str(e))
            break

        last_evaluation = evaluation
        score = evaluation.get("overall_score", 1.0)
        issues = evaluation.get("issues", [])

        if original_score is None:
            original_score = score

        log.info("reflection_evaluation", iteration=i, score=score, issues=issues)

        events.append({
            "type": "reflection_critique",
            "payload": json.dumps({
                "iteration": i,
                "score": score,
                "issues": issues,
                "suggestions": evaluation.get("suggestions", []),
            }),
        })

        # Good enough — stop
        if score >= Config.REFLECTION_QUALITY_THRESHOLD:
            log.info("reflection_passed", iteration=i, score=score)
            break

        # Evaluator says no refinement needed
        if not evaluation.get("needs_refinement", False):
            log.info("reflection_no_refinement_needed", iteration=i, score=score)
            break

        events.append({
            "type": "reflection_refining",
            "payload": json.dumps({"iteration": i, "step": "Refining response..."}),
        })

        try:
            refined = refine_response(
                query, current_text, tools_used, evaluation, observations,
                memory_context=memory_context,
            )
        except Exception as e:
            log.warning("reflection_refine_failed", iteration=i, error=str(e))
            break

        if refined is not None and "text" in refined:
            current = refined
            log.info("reflection_refined", iteration=i)
        else:
            log.warning("reflection_refine_failed_keeping_previous", iteration=i)
            break

    refined_score = current.get("confidence", original_score)

    return {
        "framed_response": current,
        "reflection_score": original_score,
        "refined_score": refined_score,
        "last_evaluation": last_evaluation,
        "events_buffer": events,
    }
