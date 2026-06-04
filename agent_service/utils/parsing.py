"""ReACT output parsing and LLM JSON stripping utilities."""

import json
import re


def parse_react_output(text: str):
    """Parse LLM output into thought, action/answer components."""
    thought = ""
    action = None
    action_input = None
    answer = None

    # Extract Thought
    thought_match = re.search(r"Thought:\s*(.+?)(?=\nAction:|\nAnswer:|\Z)", text, re.DOTALL)
    if thought_match:
        thought = thought_match.group(1).strip()

    # Check for Action — use greedy match inside parens to handle nested JSON
    action_match = re.search(r"Action:\s*(\w+)\((.+)\)\s*$", text, re.DOTALL)
    if action_match:
        action = action_match.group(1).strip()
        raw_input = action_match.group(2).strip()
        try:
            json.loads(raw_input)
            action_input = raw_input
        except (json.JSONDecodeError, ValueError):
            # Keep raw input — downstream tool validation will handle it
            action_input = raw_input

    # Check for Answer
    answer_match = re.search(r"Answer:\s*(.+?)$", text, re.DOTALL)
    if answer_match:
        answer = answer_match.group(1).strip()

    return thought, action, action_input, answer


def build_react_history(steps: list) -> str:
    """Build the history string from previous ReACT steps."""
    if not steps:
        return "No previous reasoning steps."

    history = "Previous reasoning:\n"
    for step in steps:
        history += f"Thought {step['iteration']}: {step['thought']}\n"
        if step.get("action"):
            history += f"Action {step['iteration']}: {step['action']}({step.get('action_input', '{}')})\n"
            history += f"Observation {step['iteration']}: {step.get('observation', 'N/A')}\n"
    return history


def strip_llm_json(text: str) -> str:
    """Strip markdown code fences from LLM JSON output."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text
