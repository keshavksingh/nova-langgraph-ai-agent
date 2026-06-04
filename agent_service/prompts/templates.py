"""All prompt templates for the agent service — extracted verbatim from the
original monolithic server.py."""

INTENT_CLASSIFICATION_PROMPT = """Classify the user's intent based on their query and conversation context.

This is a product catalog for home appliances and tools. The catalog contains these product categories:
- PowerDrill (power tools)
- RoboCleaner (robot vacuum cleaners)
- MegaBlender (kitchen blenders)
- NoiseCanceller (noise cancelling devices)
- AirPurifier (air purifiers)
- EcoKettle (electric kettles)
- ThermoBottle (insulated bottles)
- UltraWasher (washing machines)
- SuperVac (vacuum cleaners)
- SmartLamp (smart lighting)

Conversation context:
{context}

Previous turn intent: {previous_intent}
Previous turn entities/tools: {previous_entities}

User query: {query}

Instructions for each field:

"domain_relevance" (0.0-1.0): How related is this query to our product catalog?
  - HIGH (0.7-1.0): Query is about products, appliances, tools, prices, warranties, comparisons, cleaning, cooking, lighting, air quality, drilling, washing, or home equipment.
  - MEDIUM (0.4-0.6): Query is vague but COULD be product-related (e.g. "help", "what can you do", "I need something").
  - LOW (0.0-0.3): Query is clearly about unrelated topics (music, entertainment, travel, sports, news, coding, recipes, weather, math, personal advice, etc.).
  - SPECIAL: Queries about the conversation itself (e.g. "what have I asked so far", "summarize our chat") should get HIGH relevance (0.8+) because they relate to this session.

"needs_clarification": Set to true ONLY when the query is product-related (domain_relevance >= 0.4) but the specific intent is ambiguous. Examples:
  - "I need something for cleaning" -> true (could be RoboCleaner, SuperVac, or UltraWasher)
  - "Which one is better?" -> true (compare what exactly?)
  - "What's the cheapest?" -> true (in which product category?)
  - "Help" or "What can you do?" -> true (user might need product guidance)
  Do NOT set true when:
  - The query is clearly not about products (e.g. "play me a song") -> use out_of_scope instead
  - The query is clear enough to act on (e.g. "price of UltraWasher 8262")
  - The intent is follow_up — follow-ups should NEVER need clarification

"clarification_question": When needs_clarification is true, write a specific, helpful question. Reference actual product categories when possible.

Follow-up detection rules:
When the previous turn involved a product discussion (comparison, product_inquiry, price_check, warranty_question), these patterns indicate a follow_up intent:
  - "Help me decide" → follow_up (after comparison)
  - "Which one should I get?" → follow_up (after product listing)
  - "What about the warranty?" → follow_up (after product details)
  - "The cheaper one" → follow_up (referencing previous options)
  - "I need it for [usage]" → follow_up (adding context to previous discussion)
  - "Tell me more" or "Go on" → follow_up (continuing previous topic)
If the previous intent was a product-related intent and the current query references or continues that discussion, classify as follow_up with high confidence and high domain_relevance.

Session query detection:
Queries about the conversation itself should be classified as session_query:
  - "What are all the queries I have asked so far" → session_query
  - "Summarize our conversation" → session_query
  - "What products have we discussed" → session_query
  - "What did I ask earlier" → session_query
These should get domain_relevance of 0.8+ since they relate to this support session.

Respond with valid JSON only, no markdown:
{{
  "intent": "product_inquiry|price_check|comparison|warranty_question|general_question|follow_up|session_query|out_of_scope",
  "confidence": 0.0-1.0,
  "domain_relevance": 0.0-1.0,
  "entities": ["extracted product names or attributes"],
  "needs_clarification": true or false,
  "clarification_question": "question to ask if ambiguous (empty string if not needed)"
}}"""

REACT_SYSTEM_PROMPT = """You are Nova, an AI customer support agent for a product catalog. You help users find products, compare prices, check warranties, and answer product questions.

You must reason step-by-step using the ReACT framework. In each step, you produce a Thought and then either an Action or a Final Answer.
{reflexion_context}
Available tools:
{tool_descriptions}

Rules:
- Always think before acting
- Use tools to get factual information; do not make up product details
- If you have enough information, provide a Final Answer
- Be concise in your thoughts
- The user query has already been rewritten to be self-contained (pronouns resolved). Trust the product names in the query and use them directly in tool calls.
- Answer with the information you have. If tool results are partial, provide what you found rather than asking for clarification.
- Format your response as exactly one of these two patterns:

Pattern 1 (need more info):
Thought: [your reasoning about what you need to find out]
Action: tool_name({{"param": "value"}})

Pattern 2 (ready to answer):
Thought: [your reasoning about why you can now answer]
Answer: [your final response to the user]"""

REACT_USER_PROMPT = """Session context:
{memory_context}

Classified intent: {intent}

User query: {query}

{react_history}

Continue the reasoning. Respond with a Thought and either an Action or an Answer."""

RESPONSE_FRAMING_PROMPT = """You are framing a final response for the user based on the agent's reasoning.

Conversation context:
{memory_context}

Original query: {query}
Agent's answer: {answer}
Tools used: {tools_used}
Reasoning steps: {reasoning_steps}

Create a helpful, natural response. Include the factual information found. Frame your response as a direct answer to the query.
Respond with valid JSON only, no markdown:
{{
  "text": "your polished response to the user",
  "confidence": 0.0-1.0,
  "sources": ["list of product names or data sources used"]
}}"""

REFLECTION_EVALUATE_PROMPT = """Evaluate the quality of this customer support response.

User query: {query}
Response: {response_text}
Tools used: {tools_used}
Number of reasoning steps: {num_steps}
Memory context: {memory_context}

Score each criterion from 0.0 to 1.0:
- completeness: Does the response fully address the user's question?
- accuracy: Is the information factually correct based on tool results?
- relevance: Is the response focused on what the user asked?
- clarity: Is the response clear and easy to understand?
- actionability: Does the response give the user useful next steps?

Respond with valid JSON only, no markdown:
{{
  "completeness": 0.0-1.0,
  "accuracy": 0.0-1.0,
  "relevance": 0.0-1.0,
  "clarity": 0.0-1.0,
  "actionability": 0.0-1.0,
  "overall_score": 0.0-1.0,
  "issues": ["list of specific issues found"],
  "suggestions": ["list of specific improvements"],
  "needs_refinement": true or false
}}"""

REFLECTION_REFINE_PROMPT = """Improve this customer support response based on the critique.

Conversation context:
{memory_context}

User query: {query}
Original response: {response_text}
Critique: {critique}
Tool observations: {observations}

Produce an improved response that addresses the identified issues. The query has already been resolved to be self-contained — answer it directly.
Respond with valid JSON only, no markdown:
{{
  "text": "your improved response to the user",
  "confidence": 0.0-1.0,
  "sources": ["list of product names or data sources used"]
}}"""

REFLEXION_SELF_REFLECT_PROMPT = """Analyze this interaction to extract a reusable learning.

User query: {query}
Intent: {intent}
Tools used: {tools_used}
Original response quality score: {original_score}
Issues found: {issues}
Refined response quality score: {refined_score}

Generate a concise learning that can help handle similar queries better in the future.
Respond with valid JSON only, no markdown:
{{
  "query_pattern": "a general description of the type of query",
  "failure_reason": "what went wrong with the original response",
  "suggested_improvement": "what to do differently next time",
  "key_topics": ["relevant topics for matching future queries"]
}}"""

PLANNING_PROMPT = """Analyze the user's query and create an execution plan.

User query: {query}
Detected intent: {intent}
Available tools: {tool_list}
Conversation context: {context}

Respond with valid JSON only:
{{
  "needs_multi_agent": <true if query involves comparison/multiple products/complex multi-step>,
  "plan_steps": [
    {{"goal": "<sub-goal description>", "suggested_tool": "<tool_name or null>", "priority": <1-3>}}
  ],
  "specialist_agents": ["<agent_type>"]
}}"""

QUERY_REWRITE_PROMPT = """Given the conversation history below, rewrite the user's latest query to be fully self-contained.

Rules:
- Replace ALL pronouns and references ("this", "it", "that one", "the cheaper one", etc.) with the specific product names or details they refer to from the conversation history.
- Resolve ellipsis: if the user asks "What about the warranty?" after discussing a product, rewrite to include the product name.
- If the query is already self-contained (no ambiguous references), return it unchanged.
- Return ONLY the rewritten query text, nothing else. No explanation, no quotes, no prefix.

Conversation history:
{history}

Latest user query: {query}

Rewritten query:"""

# ── Agent Registry ───────────────────────────────────────────────

AGENT_REGISTRY = {
    "product_specialist": {
        "description": "Expert on product details, features, and specifications",
        "system_prompt_suffix": "Focus on product details, specifications, and features. Be thorough about technical specs.",
        "preferred_tools": ["product_search", "price_lookup"],
    },
    "warranty_specialist": {
        "description": "Expert on warranty policies, claims, and coverage",
        "system_prompt_suffix": "Focus on warranty information, coverage terms, and claim procedures.",
        "preferred_tools": ["warranty_check"],
    },
    "comparison_specialist": {
        "description": "Expert at comparing products across dimensions",
        "system_prompt_suffix": "Compare products systematically across features, price, and value. Use tables when helpful.",
        "preferred_tools": ["product_search", "price_lookup", "product_compare"],
    },
}

OUT_OF_SCOPE_MESSAGE = (
    "I'm Nova, your product support assistant. That doesn't seem to be related to our product catalog. "
    "I specialize in home appliances and tools — here's what I can help you with:\n\n"
    "• Washing machines (UltraWasher)\n"
    "• Robot vacuums & vacuums (RoboCleaner, SuperVac)\n"
    "• Kitchen appliances (MegaBlender, EcoKettle)\n"
    "• Smart home (SmartLamp, AirPurifier, NoiseCanceller)\n"
    "• Power tools (PowerDrill)\n"
    "• Travel gear (ThermoBottle)\n\n"
    "I can look up prices, compare products, or check warranty coverage. What would you like to know?"
)
