"""Memory context builder for constructing structured context from conversation turns."""

from shared.config import Config

_CATALOG_PRODUCTS = [
    "PowerDrill", "RoboCleaner", "MegaBlender", "NoiseCanceller",
    "AirPurifier", "EcoKettle", "ThermoBottle", "UltraWasher",
    "SuperVac", "SmartLamp",
]


def build_memory_context(turns) -> str:
    """Build structured context string from conversation turns.

    Produces three sections:
    1. Conversation Flow — a semantic summary of each exchange (what was asked,
       what was answered) so the LLM sees the shape of the conversation.
    2. Active Context — products mentioned, intents used, tools called.
    3. Recent Exchange — the latest user+assistant turn preserved in full
       so the LLM has complete detail for the most recent topic.
    """
    if not turns:
        return "No previous conversation."

    max_turns = Config.MEMORY_CONTEXT_MAX_TURNS
    truncate_len = Config.MEMORY_CONTEXT_TRUNCATE_LENGTH

    # ── Section 1: Conversation Flow ─────────────────────────────
    # Pair user+assistant turns into exchanges for a semantic overview
    flow_lines = ["=== Conversation Flow ==="]
    exchange_num = 0
    i = 0
    turn_list = list(turns[-max_turns:])
    while i < len(turn_list):
        turn = turn_list[i]
        if turn.role == "user":
            exchange_num += 1
            user_content = turn.content or ""
            # Look for the next assistant turn
            assistant_summary = "(no response yet)"
            if i + 1 < len(turn_list) and turn_list[i + 1].role == "assistant":
                asst_turn = turn_list[i + 1]
                asst_content = asst_turn.content or ""
                intent = getattr(asst_turn, "intent", None)
                intent_tag = f" [{intent}]" if intent else ""
                # Summarize older assistant turns, keep latest in full in Section 3
                if i + 1 < len(turn_list) - 1 and len(asst_content) > truncate_len:
                    assistant_summary = asst_content[:truncate_len] + "..." + intent_tag
                else:
                    assistant_summary = asst_content + intent_tag
                i += 1  # skip the assistant turn
            flow_lines.append(f"{exchange_num}. User: {user_content}")
            flow_lines.append(f"   Assistant: {assistant_summary}")
        else:
            # Standalone assistant turn (e.g. clarification without preceding user turn)
            exchange_num += 1
            content = turn.content or ""
            intent = getattr(turn, "intent", None)
            intent_tag = f" [{intent}]" if intent else ""
            flow_lines.append(f"{exchange_num}. Assistant{intent_tag}: {content}")
        i += 1

    # ── Section 2: Active Context ────────────────────────────────
    products_mentioned = set()
    intents_seen = set()
    tools_called = set()

    for turn in turn_list:
        content_lower = (turn.content or "").lower()
        for product in _CATALOG_PRODUCTS:
            if product.lower() in content_lower:
                products_mentioned.add(product)

        intent = getattr(turn, "intent", None)
        if intent:
            intents_seen.add(intent)

        # tool_calls is now repeated ToolCall messages
        tc_list = list(turn.tool_calls) if turn.tool_calls else []
        for tc in tc_list:
            if tc.tool_name:
                tools_called.add(tc.tool_name)

    context_lines = ["\n=== Active Context ==="]
    if products_mentioned:
        context_lines.append(f"Products discussed: {', '.join(sorted(products_mentioned))}")
    if intents_seen:
        context_lines.append(f"Intents: {', '.join(sorted(intents_seen))}")
    if tools_called:
        context_lines.append(f"Tools used: {', '.join(sorted(tools_called))}")
    if not products_mentioned and not intents_seen and not tools_called:
        context_lines.append("(new conversation)")

    # ── Section 3: Latest Exchange (full detail) ─────────────────
    latest_lines = ["\n=== Latest Exchange ==="]
    # Walk backwards to find the last user+assistant pair
    last_user = None
    last_assistant = None
    for turn in reversed(list(turns)):
        if turn.role == "assistant" and last_assistant is None:
            last_assistant = turn
        elif turn.role == "user" and last_user is None:
            last_user = turn
        if last_user and last_assistant:
            break

    if last_user:
        latest_lines.append(f"User: {last_user.content}")
    if last_assistant:
        intent = getattr(last_assistant, "intent", None)
        intent_tag = f" [intent: {intent}]" if intent else ""
        latest_lines.append(f"Assistant{intent_tag}: {last_assistant.content}")

    return "\n".join(flow_lines + context_lines + latest_lines)
