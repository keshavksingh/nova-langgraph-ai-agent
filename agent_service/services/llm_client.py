"""LLM client wrappers — gRPC LLM helpers for all agent LLM calls."""

import json

import protos.llm_service_pb2 as llm_pb2

from shared.config import Config
from shared.resilience import grpc_retry

from agent_service.services import grpc_clients
from agent_service.utils.parsing import strip_llm_json
from agent_service.prompts.templates import (
    REACT_SYSTEM_PROMPT,
    REACT_USER_PROMPT,
)


@grpc_retry
def execute_react_step(query, memory_context, tool_descriptions, react_history,
                       reflexion_context="", intent=""):
    """Execute one iteration of the ReACT loop via LLM."""
    llm_stub = grpc_clients.get_llm_stub()

    system = REACT_SYSTEM_PROMPT.format(
        tool_descriptions=tool_descriptions,
        reflexion_context=reflexion_context,
    )
    user = REACT_USER_PROMPT.format(
        memory_context=memory_context,
        query=query,
        react_history=react_history,
        intent=intent or "general",
    )

    response = llm_stub.GenerateAnswer(llm_pb2.LLMRequest(
        prompt=user,
        system_prompt=system,
        temperature=Config.DEFAULT_TEMPERATURE,
        max_tokens=Config.DEFAULT_MAX_TOKENS,
    ), timeout=Config.GRPC_TIMEOUT_LLM)

    return response.completion


@grpc_retry
def classify_intent(query, context, previous_intent="", previous_entities=""):
    """Classify user intent using the LLM."""
    from agent_service.prompts.templates import INTENT_CLASSIFICATION_PROMPT

    llm_stub = grpc_clients.get_llm_stub()

    prompt = INTENT_CLASSIFICATION_PROMPT.format(
        context=context,
        query=query,
        previous_intent=previous_intent or "none",
        previous_entities=previous_entities or "none",
    )
    response = llm_stub.GenerateAnswer(llm_pb2.LLMRequest(
        prompt=prompt,
        system_prompt="You are an intent classifier. Respond with valid JSON only.",
        temperature=Config.INTENT_TEMPERATURE,
        max_tokens=Config.INTENT_MAX_TOKENS,
    ), timeout=Config.GRPC_TIMEOUT_LLM)

    try:
        result = json.loads(strip_llm_json(response.completion))
        return result
    except json.JSONDecodeError:
        return {
            "intent": "general_question",
            "confidence": 0.5,
            "domain_relevance": 0.5,
            "entities": [],
            "needs_clarification": False,
            "clarification_question": "",
        }


@grpc_retry
def frame_response(query, answer, tools_used, reasoning_steps, memory_context=""):
    """Frame the final response with confidence and sources."""
    from agent_service.prompts.templates import RESPONSE_FRAMING_PROMPT

    llm_stub = grpc_clients.get_llm_stub()

    prompt = RESPONSE_FRAMING_PROMPT.format(
        query=query,
        answer=answer,
        tools_used=", ".join(tools_used) if tools_used else "none",
        reasoning_steps=reasoning_steps,
        memory_context=memory_context[:800] if memory_context else "No previous conversation.",
    )

    response = llm_stub.GenerateAnswer(llm_pb2.LLMRequest(
        prompt=prompt,
        system_prompt="You are a response formatter. Respond with valid JSON only.",
        temperature=0.2,
        max_tokens=Config.DEFAULT_MAX_TOKENS,
    ), timeout=Config.GRPC_TIMEOUT_LLM)

    try:
        return json.loads(strip_llm_json(response.completion))
    except json.JSONDecodeError:
        return {
            "text": answer,
            "confidence": 0.7,
            "sources": [],
        }


@grpc_retry
def evaluate_response(query, response_text, tools_used, num_steps, memory_context):
    """LLM call to score response quality on multiple criteria."""
    from agent_service.prompts.templates import REFLECTION_EVALUATE_PROMPT

    llm_stub = grpc_clients.get_llm_stub()

    prompt = REFLECTION_EVALUATE_PROMPT.format(
        query=query,
        response_text=response_text,
        tools_used=", ".join(tools_used) if tools_used else "none",
        num_steps=num_steps,
        memory_context=(memory_context or "No previous conversation.")[:500],
    )

    response = llm_stub.GenerateAnswer(llm_pb2.LLMRequest(
        prompt=prompt,
        system_prompt="You are a quality evaluator. Respond with valid JSON only.",
        temperature=Config.REFLECTION_TEMPERATURE,
        max_tokens=Config.REFLECTION_MAX_TOKENS,
    ), timeout=Config.GRPC_TIMEOUT_LLM)

    try:
        return json.loads(strip_llm_json(response.completion))
    except json.JSONDecodeError:
        # Return a passing-but-not-perfect score so we don't silently skip
        # quality control, but also don't trigger unnecessary refinement
        # when the evaluator itself is malfunctioning.
        return {
            "completeness": 0.8, "accuracy": 0.8, "relevance": 0.8,
            "clarity": 0.8, "actionability": 0.8,
            "overall_score": 0.8, "issues": ["evaluation_parse_failure"],
            "suggestions": [],
            "needs_refinement": False,
        }


@grpc_retry
def refine_response(query, response_text, tools_used, evaluation, observations,
                    memory_context=""):
    """LLM call to produce an improved response based on critique."""
    from agent_service.prompts.templates import REFLECTION_REFINE_PROMPT

    llm_stub = grpc_clients.get_llm_stub()

    prompt = REFLECTION_REFINE_PROMPT.format(
        query=query,
        response_text=response_text,
        critique=json.dumps({
            "overall_score": evaluation.get("overall_score", 0),
            "issues": evaluation.get("issues", []),
            "suggestions": evaluation.get("suggestions", []),
        }),
        observations=observations[:1000],
        memory_context=memory_context[:500] if memory_context else "No previous conversation.",
    )

    response = llm_stub.GenerateAnswer(llm_pb2.LLMRequest(
        prompt=prompt,
        system_prompt="You are a response refiner. Respond with valid JSON only.",
        temperature=Config.REFLECTION_TEMPERATURE,
        max_tokens=Config.DEFAULT_MAX_TOKENS,
    ), timeout=Config.GRPC_TIMEOUT_LLM)

    try:
        return json.loads(strip_llm_json(response.completion))
    except json.JSONDecodeError:
        return None


@grpc_retry
def generate_plan(query, intent, tool_list, context):
    """LLM call to decompose query into sub-goals."""
    from agent_service.prompts.templates import PLANNING_PROMPT

    llm_stub = grpc_clients.get_llm_stub()

    prompt = PLANNING_PROMPT.format(
        query=query,
        intent=intent,
        tool_list=tool_list,
        context=context[:500],
    )

    response = llm_stub.GenerateAnswer(llm_pb2.LLMRequest(
        prompt=prompt,
        system_prompt="You are a planning agent. Respond with valid JSON only.",
        temperature=Config.PLANNING_TEMPERATURE,
        max_tokens=Config.PLANNING_MAX_TOKENS,
    ), timeout=Config.GRPC_TIMEOUT_LLM)

    try:
        return json.loads(strip_llm_json(response.completion))
    except json.JSONDecodeError:
        return {"needs_multi_agent": False, "plan_steps": [], "specialist_agents": []}


@grpc_retry
def rewrite_query(query, history_turns):
    """Rewrite a follow-up query to be self-contained using LLM intelligence."""
    from agent_service.prompts.templates import QUERY_REWRITE_PROMPT

    if not history_turns:
        return query

    # Build a compact history string for the rewriter
    history_lines = []
    for turn in history_turns[-(Config.MEMORY_CONTEXT_MAX_TURNS):]:
        role = "User" if turn.role == "user" else "Assistant"
        content = turn.content or ""
        if len(content) > 300:
            content = content[:300] + "..."
        history_lines.append(f"{role}: {content}")

    history_text = "\n".join(history_lines)

    llm_stub = grpc_clients.get_llm_stub()
    prompt = QUERY_REWRITE_PROMPT.format(history=history_text, query=query)

    response = llm_stub.GenerateAnswer(llm_pb2.LLMRequest(
        prompt=prompt,
        system_prompt="You are a query rewriter. Return ONLY the rewritten query, nothing else.",
        temperature=Config.QUERY_REWRITE_TEMPERATURE,
        max_tokens=Config.QUERY_REWRITE_MAX_TOKENS,
    ), timeout=Config.GRPC_TIMEOUT_LLM)

    rewritten = (response.completion or "").strip()

    max_rewrite_len = max(len(query) * 5, 200)
    if not rewritten or len(rewritten) > max_rewrite_len:
        return query

    return rewritten


@grpc_retry
def generate_reflexion_insight(query, intent, tools_used, evaluation, original_score,
                               refined_score):
    """LLM call to produce a reusable learning from a poor interaction."""
    from agent_service.prompts.templates import REFLEXION_SELF_REFLECT_PROMPT

    llm_stub = grpc_clients.get_llm_stub()

    prompt = REFLEXION_SELF_REFLECT_PROMPT.format(
        query=query,
        intent=intent,
        tools_used=", ".join(tools_used) if tools_used else "none",
        original_score=original_score,
        issues=json.dumps(evaluation.get("issues", [])),
        refined_score=refined_score,
    )

    response = llm_stub.GenerateAnswer(llm_pb2.LLMRequest(
        prompt=prompt,
        system_prompt="You are a self-reflection agent. Respond with valid JSON only.",
        temperature=Config.REFLECTION_TEMPERATURE,
        max_tokens=Config.REFLECTION_MAX_TOKENS,
    ), timeout=Config.GRPC_TIMEOUT_LLM)

    try:
        return json.loads(strip_llm_json(response.completion))
    except json.JSONDecodeError:
        return None


@grpc_retry
def synthesize_multi_agent_response(results, query):
    """LLM call to combine specialist outputs into a coherent answer."""
    llm_stub = grpc_clients.get_llm_stub()

    parts = []
    for agent_type, result_text, tools_used in results:
        parts.append(f"[{agent_type}]:\n{result_text}")

    combined = "\n\n".join(parts)

    prompt = f"""Synthesize these specialist agent outputs into a single coherent response for the user.

Original query: {query}

Specialist outputs:
{combined}

Provide a unified, well-structured response that combines all the specialist findings. Be concise and helpful."""

    response = llm_stub.GenerateAnswer(llm_pb2.LLMRequest(
        prompt=prompt,
        system_prompt="You are a response synthesizer. Combine specialist outputs into a clear, unified answer.",
        temperature=0.3,
        max_tokens=Config.DEFAULT_MAX_TOKENS,
    ), timeout=Config.GRPC_TIMEOUT_LLM)

    return response.completion


@grpc_retry
def generate_simple_response(query, memory_context):
    """Generate a simple LLM response for intents that don't need tools."""
    llm_stub = grpc_clients.get_llm_stub()
    response = llm_stub.GenerateAnswer(llm_pb2.LLMRequest(
        prompt=f"Conversation context:\n{memory_context}\n\nUser: {query}",
        system_prompt="You are Nova, a friendly customer support assistant for a product catalog. Respond helpfully and concisely.",
        temperature=0.5,
        max_tokens=512,
    ), timeout=Config.GRPC_TIMEOUT_LLM)
    return response.completion or "I'm sorry, I couldn't generate a response right now. Please try again."
