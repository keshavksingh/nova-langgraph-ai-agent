"""AgentState TypedDict — the single state object that flows through the LangGraph."""

from typing import TypedDict, Optional, Any, Annotated
from operator import add


class AgentState(TypedDict):
    # Request identity
    session_id: str
    customer_id: str
    original_query: str              # Raw input (immutable)
    query: str                       # Working query (may be rewritten)
    start_time: float

    # Memory context
    history_turns: list[Any]         # Protobuf ConversationTurn objects
    memory_context: str
    previous_intent: str
    previous_entities: str

    # Guardrails
    input_guardrail_safe: bool
    input_guardrail_issues: list[dict]

    # Intent classification
    intent_result: Optional[dict]
    intent: str
    confidence: float
    domain_relevance: float

    # Planning
    plan: Optional[dict]
    plan_steps: list[dict]
    needs_multi_agent: bool

    # Tool metadata (fetched once)
    tool_descriptions: str
    available_tools: list[str]
    tool_schemas: dict

    # ReACT loop
    react_steps: list[dict]
    tools_used: list[str]
    final_answer: Optional[str]
    react_iteration: int
    reflexion_context: str
    _pending_thought: str            # Transient: current think output
    _pending_action: Optional[str]
    _pending_action_input: Optional[str]

    # Multi-agent
    specialist_results: list[dict]
    synthesized_answer: Optional[str]

    # Response
    framed_response: Optional[dict]  # {text, confidence, sources}

    # Reflection
    reflection_score: Optional[float]
    refined_score: Optional[float]
    last_evaluation: Optional[dict]

    # Output
    output_sanitized: bool
    output_redactions: list[str]

    # Recommendations
    recommendations: list[str]

    # Event buffer — uses add reducer for append semantics
    events_buffer: Annotated[list[dict], add]

    # Routing
    route: str

    # Error
    error: Optional[str]
