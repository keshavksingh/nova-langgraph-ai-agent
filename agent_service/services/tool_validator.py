"""Tool parameter and result validation logic — extracted from server.py."""

import json

from shared.config import Config


def validate_tool_params(tool_name, params_json, schema):
    """Validate tool call parameters against their schema.

    Returns (is_valid, parsed_params, error_message).
    Lightweight checks — no jsonschema dependency.
    """
    if not Config.TOOL_VALIDATION_ENABLED:
        return True, params_json, ""

    # Check JSON parseability
    try:
        params = json.loads(params_json) if isinstance(params_json, str) else params_json
    except (json.JSONDecodeError, TypeError):
        return False, params_json, f"Invalid JSON for {tool_name} parameters: {params_json}"

    if not schema:
        return True, json.dumps(params) if not isinstance(params_json, str) else params_json, ""

    properties = schema.get("properties", {})
    required = schema.get("required", [])

    # Check required fields
    for field in required:
        if field not in params:
            return False, params_json, f"Missing required field '{field}' for tool {tool_name}"
        if params[field] is None or (isinstance(params[field], str) and not params[field].strip()):
            return False, params_json, f"Required field '{field}' is empty for tool {tool_name}"

    # Basic type checks
    for field, value in params.items():
        if field not in properties:
            continue
        expected_type = properties[field].get("type", "")
        if expected_type == "string" and not isinstance(value, str):
            return False, params_json, f"Field '{field}' should be a string for tool {tool_name}, got {type(value).__name__}"
        if expected_type == "integer" and not isinstance(value, int):
            return False, params_json, f"Field '{field}' should be an integer for tool {tool_name}, got {type(value).__name__}"
        if expected_type == "number" and not isinstance(value, (int, float)):
            return False, params_json, f"Field '{field}' should be a number for tool {tool_name}, got {type(value).__name__}"
        if expected_type == "array" and not isinstance(value, list):
            return False, params_json, f"Field '{field}' should be an array for tool {tool_name}, got {type(value).__name__}"

    return True, params_json, ""


def validate_tool_result(tool_name, result_json):
    """Validate tool output and enrich observation if issues found.

    Returns (is_valid, enriched_observation).
    """
    if not Config.TOOL_VALIDATION_ENABLED:
        return True, result_json

    try:
        result = json.loads(result_json) if isinstance(result_json, str) else result_json
    except (json.JSONDecodeError, TypeError):
        # Non-JSON result — pass through as-is
        return True, result_json

    # Check for error key in result
    if isinstance(result, dict) and "error" in result:
        enriched = f"{result_json}\nNote: The tool returned an error. Consider trying with different parameters."
        return False, enriched

    # Per-tool result completeness checks
    if isinstance(result, dict):
        items = result.get("results", result.get("products", result.get("items", None)))
        if isinstance(items, list) and len(items) == 0:
            enriched = f"{result_json}\nNote: No results found. Consider broadening your search or using different terms."
            return False, enriched

    if isinstance(result, list) and len(result) == 0:
        enriched = f"{result_json}\nNote: No results found. Consider broadening your search or using different terms."
        return False, enriched

    return True, result_json
