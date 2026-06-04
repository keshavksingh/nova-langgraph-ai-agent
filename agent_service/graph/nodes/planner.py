"""Planner node — LLM plan decomposition via llm_service gRPC."""

import json

from shared.config import Config
from shared.logging_config import setup_logging

from google.protobuf import json_format
from agent_service.services import grpc_clients
from agent_service.services.llm_client import generate_plan
from agent_service.graph.state import AgentState

import protos.tool_service_pb2 as tool_pb2

log = setup_logging("agent_service.planner")


def _fetch_tool_descriptions():
    """Fetch available tools from Tool Service, including parameter schemas."""
    tool_stub = grpc_clients.get_tool_stub()
    response = tool_stub.ListTools(tool_pb2.ListToolsRequest(), timeout=Config.GRPC_TIMEOUT_TOOL)
    descriptions = []
    tool_schemas = {}
    for tool in response.tools:
        if tool.parameter_schema.fields:
            schema_dict = json_format.MessageToDict(tool.parameter_schema)
        else:
            schema_dict = {}
        schema_str = json.dumps(schema_dict) if schema_dict else "{}"
        descriptions.append(
            f"- {tool.name}: {tool.description}\n  Parameters: {schema_str}"
        )
        tool_schemas[tool.name] = schema_dict
    return "\n".join(descriptions), [t.name for t in response.tools], tool_schemas


def generate_plan_node(state: AgentState) -> dict:
    """Generate an execution plan and fetch tool metadata.

    Also handles tool fetching since both planning and execution need tools.
    """
    intent = state.get("intent", "general_question")
    query = state["query"]
    memory_context = state.get("memory_context", "No previous conversation.")

    # Fetch tool descriptions (needed for both planning and later execution)
    tool_descriptions = None
    available_tools = None
    tool_schemas = None
    try:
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

    result = {
        "tool_descriptions": tool_descriptions,
        "available_tools": available_tools,
        "tool_schemas": tool_schemas,
    }

    # Generate plan if planning is enabled and intent is actionable
    events = []
    if Config.PLANNING_ENABLED and intent not in ("general_question", "out_of_scope"):
        try:
            available_tools_list = ", ".join(available_tools) if available_tools else "none"
            plan = generate_plan(query, intent, available_tools_list, memory_context)

            events.append({
                "type": "agent_planning",
                "payload": json.dumps({
                    "steps": plan.get("plan_steps", []),
                    "multi_agent": plan.get("needs_multi_agent", False),
                }),
            })

            result["plan"] = plan
            result["plan_steps"] = plan.get("plan_steps", [])
            result["needs_multi_agent"] = plan.get("needs_multi_agent", False)

            log.info("plan_generated",
                     steps=len(plan.get("plan_steps", [])),
                     multi_agent=plan.get("needs_multi_agent", False))
        except Exception as e:
            log.warning("planning_failed", error=str(e))
            result["plan"] = None
            result["plan_steps"] = []
            result["needs_multi_agent"] = False

    if events:
        result["events_buffer"] = events

    return result
