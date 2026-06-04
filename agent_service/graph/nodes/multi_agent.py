"""Multi-agent orchestration node — specialist agents + synthesis."""

import json

from shared.config import Config
from shared.logging_config import setup_logging

from google.protobuf.struct_pb2 import Struct
from google.protobuf import json_format

from agent_service.services import grpc_clients
from agent_service.services.llm_client import synthesize_multi_agent_response
from agent_service.services.tool_validator import validate_tool_params, validate_tool_result
from agent_service.utils.parsing import parse_react_output, build_react_history
from agent_service.prompts.templates import (
    AGENT_REGISTRY,
    REACT_SYSTEM_PROMPT,
    REACT_USER_PROMPT,
)
from agent_service.graph.state import AgentState

import protos.llm_service_pb2 as llm_pb2
import protos.tool_service_pb2 as tool_pb2

log = setup_logging("agent_service.multi_agent")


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


def _run_agent_sub_loop(agent_type, query, memory_context,
                        tool_descriptions, available_tools, tool_schemas,
                        session_id=""):
    """Run a focused ReACT loop (max 4 iterations) for a single specialist agent."""
    agent_config = AGENT_REGISTRY.get(agent_type, {})
    suffix = agent_config.get("system_prompt_suffix", "")

    steps = []
    tools_used = []
    final_answer = None
    max_sub_iterations = 4

    for iteration in range(1, max_sub_iterations + 1):
        react_history = build_react_history(steps)

        system = REACT_SYSTEM_PROMPT.format(
            tool_descriptions=tool_descriptions,
            reflexion_context=f"\nSpecialist focus: {suffix}\n" if suffix else "",
        )
        user = REACT_USER_PROMPT.format(
            memory_context=memory_context,
            query=query,
            react_history=react_history,
            intent=agent_type,
        )

        llm_stub = grpc_clients.get_llm_stub()
        response = llm_stub.GenerateAnswer(llm_pb2.LLMRequest(
            prompt=user,
            system_prompt=system,
            temperature=Config.DEFAULT_TEMPERATURE,
            max_tokens=Config.DEFAULT_MAX_TOKENS,
        ), timeout=Config.GRPC_TIMEOUT_LLM)

        thought, action, action_input, answer = parse_react_output(response.completion)

        if answer:
            final_answer = answer
            steps.append({"iteration": iteration, "thought": thought})
            break

        if action and action in available_tools:
            # Tool parameter validation
            if Config.TOOL_VALIDATION_ENABLED:
                schema = tool_schemas.get(action, {})
                is_valid, validated_params, error_msg = validate_tool_params(
                    action, action_input or "{}", schema
                )
                if not is_valid:
                    log.warning("sub_loop_tool_param_validation_failed",
                                tool=action, error=error_msg)
                    steps.append({
                        "iteration": iteration,
                        "thought": thought,
                        "action": action,
                        "action_input": action_input,
                        "observation": f"Parameter validation error: {error_msg}. Please fix the parameters and try again.",
                    })
                    continue

            try:
                tool_response = _execute_tool(session_id or "sub_loop", action, action_input or "{}")
                observation = tool_response.result if tool_response.success else f"Error: {tool_response.error}"
                tools_used.append(action)

                if Config.TOOL_VALIDATION_ENABLED and tool_response.success:
                    _, enriched_obs = validate_tool_result(action, observation)
                    observation = enriched_obs

            except Exception as e:
                observation = f"Tool execution failed: {str(e)}"

            steps.append({
                "iteration": iteration,
                "thought": thought,
                "action": action,
                "action_input": action_input,
                "observation": observation,
            })
        else:
            final_answer = response.completion
            break

    if final_answer is None:
        observations = "\n".join(
            f"- {s.get('action', 'N/A')}: {s.get('observation', 'N/A')[:200]}"
            for s in steps if s.get("observation")
        )
        final_answer = observations or "No findings."

    return final_answer, tools_used, steps


def run_multi_agent(state: AgentState) -> dict:
    """Orchestrate sequential specialist agents and synthesize results."""
    query = state["query"]
    memory_context = state.get("memory_context", "No previous conversation.")
    plan = state.get("plan") or {}
    tool_descriptions = state.get("tool_descriptions", "")
    available_tools = state.get("available_tools", [])
    tool_schemas = state.get("tool_schemas", {})

    specialist_agents = plan.get("specialist_agents", [])[:Config.MULTI_AGENT_MAX_AGENTS]
    specialist_agents = [a for a in specialist_agents if a in AGENT_REGISTRY]

    events = []
    results = []
    all_tools_used = []

    if not specialist_agents:
        # No valid specialists — return a fallback answer so the graph can
        # continue through frame_response → deliver_response without crashing.
        log.warning("multi_agent_no_valid_specialists")
        return {
            "final_answer": "I wasn't able to dispatch specialist agents for this query.",
            "tools_used": [],
            "react_steps": [],
            "specialist_results": [],
            "events_buffer": [],
        }

    session_id = state.get("session_id", "")

    for agent_type in specialist_agents:
        agent_config = AGENT_REGISTRY[agent_type]

        events.append({
            "type": "agent_started",
            "payload": json.dumps({
                "agent_type": agent_type,
                "description": agent_config["description"],
            }),
        })

        result_text, tools_used, steps = _run_agent_sub_loop(
            agent_type, query, memory_context,
            tool_descriptions, available_tools, tool_schemas,
            session_id=session_id,
        )

        results.append((agent_type, result_text, tools_used))
        all_tools_used.extend(tools_used)

        events.append({
            "type": "agent_complete",
            "payload": json.dumps({
                "agent_type": agent_type,
                "tools_used": tools_used,
            }),
        })

    # Synthesize all specialist outputs
    try:
        synthesized = synthesize_multi_agent_response(results, query)
    except Exception as e:
        log.error("synthesis_failed", error=str(e))
        synthesized = "\n\n".join(f"{r[0]}: {r[1]}" for r in results)

    return {
        "final_answer": synthesized,
        "tools_used": all_tools_used,
        "react_steps": [],  # No single ReACT steps for multi-agent
        "specialist_results": [
            {"agent_type": r[0], "result": r[1], "tools_used": r[2]}
            for r in results
        ],
        "events_buffer": events,
    }
