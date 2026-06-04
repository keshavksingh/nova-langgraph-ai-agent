"""ReACT loop node — inline iterative think/act/observe loop."""

import json
import time

from shared.config import Config
from shared.logging_config import setup_logging

from google.protobuf.struct_pb2 import Struct
from google.protobuf import json_format

from agent_service.services import grpc_clients
from agent_service.services.llm_client import execute_react_step
from agent_service.services.tool_validator import validate_tool_params, validate_tool_result
from agent_service.utils.parsing import parse_react_output, build_react_history
from agent_service.graph.state import AgentState

import protos.memory_service_pb2 as memory_pb2
import protos.tool_service_pb2 as tool_pb2

log = setup_logging("agent_service.react_loop")


def _get_reflexion_insights(customer_id, intent, query):
    """Fetch past reflexion insights from episodic memory."""
    if not Config.REFLEXION_ENABLED or not customer_id:
        return ""

    try:
        memory_stub = grpc_clients.get_memory_stub()
        response = memory_stub.GetEpisodicMemories(memory_pb2.GetEpisodicRequest(
            customer_id=customer_id,
            limit=5,
            event_type="reflexion_insight",
        ), timeout=Config.GRPC_TIMEOUT_MEMORY)

        if not response.memories:
            return ""

        query_terms = set(query.lower().split())
        relevant = []
        for mem in response.memories:
            try:
                meta = json_format.MessageToDict(mem.metadata) if mem.metadata.fields else {}
            except Exception:
                meta = {}

            mem_intent = meta.get("intent", "")
            mem_topics = set(t.lower() for t in mem.key_topics)

            if mem_intent == intent or query_terms & mem_topics:
                relevant.append(mem)

        if not relevant:
            relevant = list(response.memories)[:Config.REFLEXION_MAX_INSIGHTS_PER_QUERY]

        insights = relevant[:Config.REFLEXION_MAX_INSIGHTS_PER_QUERY]
        lines = ["\nLearnings from past interactions (use these to improve your response):"]
        for ins in insights:
            lines.append(f"- {ins.summary}")
        lines.append("")

        context = "\n".join(lines)
        log.info("reflexion_insights_loaded", count=len(insights))
        return context

    except Exception as e:
        log.warning("reflexion_insights_fetch_failed", error=str(e))
        return ""


def _execute_tool(session_id, tool_name, params_json):
    """Execute a tool via Tool Service."""
    tool_stub = grpc_clients.get_tool_stub()
    params_struct = Struct()
    try:
        params_dict = json.loads(params_json) if isinstance(params_json, str) else (params_json or {})
        if isinstance(params_dict, dict) and params_dict:
            json_format.ParseDict(params_dict, params_struct)
    except (json.JSONDecodeError, TypeError):
        pass
    response = tool_stub.ExecuteTool(tool_pb2.ExecuteToolRequest(
        session_id=session_id,
        tool_name=tool_name,
        parameters=params_struct,
    ), timeout=Config.GRPC_TIMEOUT_TOOL)
    return response


def run_react_loop(state: AgentState) -> dict:
    """Execute the full ReACT reasoning loop with tool validation."""
    session_id = state["session_id"]
    customer_id = state["customer_id"]
    query = state["query"]
    intent = state.get("intent", "general_question")
    memory_context = state.get("memory_context", "No previous conversation.")
    start_time = state["start_time"]

    tool_descriptions = state.get("tool_descriptions", "")
    available_tools = state.get("available_tools", [])
    tool_schemas = state.get("tool_schemas", {})

    # Fetch tools if not already available
    if not tool_descriptions or not available_tools:
        try:
            from agent_service.graph.nodes.planner import _fetch_tool_descriptions
            tool_descriptions, available_tools, tool_schemas = _fetch_tool_descriptions()
        except Exception as e:
            log.error("get_tools_failed", error=str(e))
            return {
                "error": "Tool service unavailable",
                "events_buffer": [{
                    "type": "error",
                    "payload": json.dumps({"message": "Tool service unavailable", "code": "TOOL_SERVICE_DOWN"}),
                }],
            }

    # Retrieve reflexion insights
    reflexion_context = _get_reflexion_insights(customer_id, intent, query)

    # Inject plan context if available
    plan = state.get("plan")
    if plan and plan.get("plan_steps"):
        plan_lines = ["\nExecution plan (follow these steps):"]
        for i, step in enumerate(plan["plan_steps"], 1):
            tool_hint = f" (use {step['suggested_tool']})" if step.get("suggested_tool") else ""
            plan_lines.append(f"  {i}. {step['goal']}{tool_hint}")
        plan_lines.append("")
        reflexion_context += "\n".join(plan_lines)

    steps = []
    tools_used = []
    final_answer = None
    events = []

    for iteration in range(1, Config.REACT_MAX_ITERATIONS + 1):
        # Check timeout
        elapsed = time.time() - start_time
        if elapsed > Config.REACT_TIMEOUT_SECONDS:
            log.warning("react_timeout", iteration=iteration, elapsed=elapsed)
            final_answer = "I'm sorry, I'm taking too long to process your request. Please try a simpler question."
            break

        # Build history and execute step
        react_history = build_react_history(steps)
        llm_output = execute_react_step(
            query, memory_context, tool_descriptions, react_history,
            reflexion_context=reflexion_context,
            intent=intent,
        )

        thought, action, action_input, answer = parse_react_output(llm_output)

        log.info(
            "react_iteration",
            iteration=iteration,
            thought=thought[:100],
            action=action,
            has_answer=answer is not None,
        )

        # Send thinking indicator
        events.append({
            "type": "agent_thinking",
            "payload": json.dumps({"step": thought[:80], "iteration": iteration}),
        })

        if answer:
            final_answer = answer
            steps.append({
                "iteration": iteration,
                "thought": thought,
            })
            break

        if action and action in available_tools:
            # Tool parameter validation
            if Config.TOOL_VALIDATION_ENABLED:
                schema = tool_schemas.get(action, {})
                is_valid, validated_params, error_msg = validate_tool_params(
                    action, action_input or "{}", schema
                )
                if not is_valid:
                    log.warning("tool_param_validation_failed",
                                tool=action, error=error_msg)
                    events.append({
                        "type": "tool_validation_error",
                        "payload": json.dumps({
                            "tool": action,
                            "error": error_msg,
                            "iteration": iteration,
                        }),
                    })
                    steps.append({
                        "iteration": iteration,
                        "thought": thought,
                        "action": action,
                        "action_input": action_input,
                        "observation": f"Parameter validation error: {error_msg}. Please fix the parameters and try again.",
                    })
                    continue

            # Execute the tool
            try:
                tool_response = _execute_tool(session_id, action, action_input or "{}")
                observation = tool_response.result if tool_response.success else f"Error: {tool_response.error}"
                tools_used.append(action)

                # Tool result validation
                if Config.TOOL_VALIDATION_ENABLED and tool_response.success:
                    _, enriched_obs = validate_tool_result(action, observation)
                    observation = enriched_obs

            except Exception as e:
                observation = f"Tool execution failed: {str(e)}"
                log.error("tool_execution_failed", tool=action, error=str(e))

            steps.append({
                "iteration": iteration,
                "thought": thought,
                "action": action,
                "action_input": action_input,
                "observation": observation,
            })
        elif action:
            # Unknown tool
            steps.append({
                "iteration": iteration,
                "thought": thought,
                "action": action,
                "action_input": action_input,
                "observation": f"Unknown tool: {action}. Available tools: {', '.join(available_tools)}",
            })
        else:
            # No action or answer — treat raw output as answer
            final_answer = llm_output
            break

    # If we exhausted iterations without an answer, force one
    if final_answer is None:
        observations = "\n".join(
            f"- {s.get('action', 'N/A')}: {s.get('observation', 'N/A')[:200]}"
            for s in steps if s.get("observation")
        )
        final_answer = f"Based on what I found:\n{observations}\n\nPlease let me know if you need more specific information."

    return {
        "react_steps": steps,
        "tools_used": tools_used,
        "final_answer": final_answer,
        "reflexion_context": reflexion_context,
        "events_buffer": events,
    }
