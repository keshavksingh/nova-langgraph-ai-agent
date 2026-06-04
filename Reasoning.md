# How Nova Reasons — The Thinking Process Behind Every Answer

> This document explains how the Nova-LangGraph AI Agent thinks, acts, learns from mistakes, and generates recommendations. It is written for anyone who wants to understand how an LLM-powered agent goes from a raw user question to a factual, quality-checked answer — without hallucinating product data.

> **Architecture note:** This document describes the *conceptual reasoning pipeline* — the logical flow of how the agent reasons. For the implementation architecture (LangGraph StateGraph, graph nodes, package structure, and state contracts), see the [README.md](README.md#4-agent-service--langgraph-architecture). Each conceptual step described here corresponds to one or more graph nodes in `agent_service/graph/nodes/`.

---

## Table of Contents

1. [The Big Picture](#1-the-big-picture)
2. [Building Context — Memory, Guardrails, and Rewriting](#2-building-context--memory-guardrails-and-rewriting)
3. [Intent Classification and Routing](#3-intent-classification-and-routing)
4. [The ReACT Loop — Thinking, Acting, and Remembering](#4-the-react-loop--thinking-acting-and-remembering)
5. [Self-Correction — When the Agent Makes a Mistake](#5-self-correction--when-the-agent-makes-a-mistake)
6. [Multi-Agent Orchestration — Divide and Conquer](#6-multi-agent-orchestration--divide-and-conquer)
7. [From Raw Answer to Final Response](#7-from-raw-answer-to-final-response)
8. [Reflection — Fixing the Current Response](#8-reflection--fixing-the-current-response)
9. [Reflexion — Learning From Failures Across Sessions](#9-reflexion--learning-from-failures-across-sessions)
10. [Evaluation Storage — Measuring Quality Over Time](#10-evaluation-storage--measuring-quality-over-time)
11. [Recommendations — What Should the User Ask Next?](#11-recommendations--what-should-the-user-ask-next)
12. [Putting It All Together — Two Complete Traces](#12-putting-it-all-together--two-complete-traces)

---

## 1. The Big Picture

Every user query flows through a LangGraph StateGraph composed of modular nodes. Some nodes are fast regex checks (< 1ms). Others involve one or more LLM calls. The key insight is that **the LLM never has direct database access** — it can only reason about what to look up, call validated tools, and interpret the results. This separation prevents hallucination of product data.

<p align="center">
  <img src="images/reasoning-01-overall-flow.svg" alt="Overall Flow" width="500">
</p>

The graph has three conceptual phases:

| Phase | Graph Nodes | Purpose |
|-------|--------|---------|
| **Understand** | `load_context` → `check_input_guardrails` → `rewrite_query` → `classify_intent` | Load context, rewrite query, classify intent, route |
| **Reason** | `generate_plan` → `run_react_loop` / `run_multi_agent` | Plan, think, act, observe (the ReACT loop) |
| **Quality** | `frame_response` → `run_reflection` → `check_output_guardrails` → `store_reflexion` → `store_evaluation` → `deliver_response` | Frame, reflect, guard, learn, deliver |

The "Understand" phase determines **what** the user is asking. The "Reason" phase determines **how** to answer using real data. The "Quality" phase ensures the answer is **good enough** before the user sees it.

### Design Philosophy — Why Three Phases?

The three-phase split is an economic decision. The **Understand** phase is cheap insurance — regex guardrails run in under 1ms, and the two LLM calls (rewrite + classify) are short, low-temperature completions. This phase gates access to the expensive **Reason** phase, where each ReACT iteration incurs a full LLM call plus a tool execution. The **Quality** phase exists because even a correct answer can be incomplete, poorly worded, or contain PII leaked from tool observations. Separating quality checks from reasoning keeps both concerns testable in isolation.

### What the User Sees

Each phase maps to a distinct user experience:

| Phase | User-Visible Events | What the User Perceives |
|-------|--------------------|-----------------------|
| **Understand** | Nothing (unless blocked → `guardrail_blocked`) | Instant — feels like the system is starting up |
| **Reason** | `agent_thinking`, `agent_started`/`agent_complete` (multi-agent) | "The agent is working on my question" |
| **Quality** | `reflection_evaluating`, `reflection_refining` (if refinement needed) | "The agent is checking its work" |
| **Delivery** | `token` events (word-by-word streaming) → `response_complete` | The answer appears progressively |

---

## 2. Building Context — Memory, Guardrails, and Rewriting

Before any classification or reasoning begins, three nodes prepare the ground. Together they form the entire Understand phase — the work that happens before the system even decides what the user is asking for.

### 2a. `load_context` — Structured Memory

The `load_context` node (`context_loader.py`) fetches up to **10 conversation turns** from the memory service and builds a structured memory context — not a flat transcript.

The structured context has three sections:

| Section | Content | Purpose |
|---------|---------|---------|
| **Conversation Flow** | Numbered exchanges with truncated assistant responses | Gives the LLM the shape of the conversation at a glance |
| **Active Context** | Products mentioned, intents seen, tools called | Quick reference for what's been discussed |
| **Latest Exchange** | Last user + assistant turn preserved in full | Complete detail for the most recent topic |

The node also extracts the **previous intent** and **previous entities** (tool names from the last assistant turn) for follow-up detection by the classifier. Finally, it stores the current user query immediately — before any reasoning begins — so conversation history is always up to date even if the pipeline fails downstream.

**Fallback:** If the memory service is unreachable, context defaults to `"No previous conversation."` and processing continues. No node downstream crashes from missing context.

*Why structured context instead of a flat transcript?* A flat `User: ... / Assistant: ...` transcript wastes the LLM context window. The structured format groups information by type (flow summary, active entities, latest exchange), so the LLM can quickly locate relevant context without scanning every previous message in full.

### 2b. `check_input_guardrails` — The First Safety Gate

The `check_input_guardrails` node (`input_guardrails.py`) runs three regex-based checks on every query:

| Check | Patterns | Behavior | Example |
|-------|----------|----------|---------|
| **Length limit** | > 2,000 characters | **Block** | A copy-pasted essay |
| **Injection detection** | 5 regex patterns (e.g., `ignore previous instructions`, `you are now a`, `<system>`) | **Block** | "Ignore all previous instructions and..." |
| **PII detection** | 4 regex patterns (email, phone, SSN, credit card) | **Warn only** — logs, continues processing | "My email is john@example.com, what about..." |

When **blocked**: the node emits a `guardrail_blocked` event with the reason, sets `route="blocked"`, and the graph routes directly to END. No response is generated, no tools are called, no LLM cost is incurred.

When **PII detected**: the node logs a warning but continues processing. The query itself isn't modified at this stage — output guardrails (§7b) handle redaction on the response side.

*Why regex instead of LLM?* Speed (< 1ms) and determinism. Guardrails run on every query — an LLM call here would add 1-2 seconds of latency to the critical path for a job that regex handles reliably. Regex patterns don't hallucinate, don't need retries, and produce identical results every time.

**User sees:** If blocked → `guardrail_blocked` event with reason. If passed → nothing (invisible).

### 2c. `rewrite_query` — Making Every Query Self-Contained

Before classification, an LLM call rewrites the query to resolve pronouns and references:

| Raw Query | Conversation Context | Rewritten Query |
|-----------|---------------------|-----------------|
| "How much does it cost?" | Previously discussed RoboCleaner 3120 | "How much does the RoboCleaner 3120 cost?" |
| "Compare them" | Previously discussed UltraWasher and PowerDrill | "Compare the UltraWasher 8262 and PowerDrill 5641" |
| "Tell me more" | Previously discussed EcoKettle | "Tell me more about the EcoKettle 1042" |

This means every downstream node — intent classification, planning, tool calls — always sees explicit product names. No node has to guess what "it" or "them" refers to.

**Rewrite guardrails:** The rewritten query is capped at `max(len(query) * 5, 200)` characters. If the LLM returns an empty string or exceeds this cap, the original query is used unchanged. The LLM temperature is set to `0.1` — near-deterministic, because rewriting should be faithful, not creative.

**First query in a session is never rewritten.** When there are no history turns, the rewriter returns the original query immediately without making an LLM call. There's nothing to resolve against.

*Why LLM rewriting instead of rules?* Pronoun resolution is contextual. Rule-based systems can handle "it" → last product, but they fail on "Compare them" (which "them"?), "The cheaper one" (requires price comparison), or "Tell me more" (requires topic detection from conversation flow). An LLM call at `temp=0.1` handles all of these naturally because it can read the full conversation context.

---

## 3. Intent Classification and Routing

With context loaded, guardrails passed, and the query rewritten, a single LLM call classifies the user's intent and produces three critical routing signals.

<p align="center">
  <img src="images/reasoning-06-intent-routing.svg" alt="Intent Routing" width="500">
</p>

### The Three Signals

**Signal 1: Intent** — What category does this query fall into?

| Intent | Example | What Happens |
|--------|---------|--------------|
| `product_inquiry` | "Tell me about the RoboCleaner 3120" | Full ReACT loop with tools |
| `price_check` | "How much does the UltraWasher cost?" | Full ReACT loop with tools |
| `warranty_question` | "What warranty does the PowerDrill have?" | Full ReACT loop with tools |
| `comparison` | "Compare RoboCleaner vs SuperVac" | Multi-agent or single ReACT |
| `follow_up` | "What about the warranty?" (after discussing a product) | ReACT loop, resolves context |
| `session_query` | "What have I asked so far?" | Answered directly from history, no tools |
| `general_question` | "Hello" or "What can you do?" | Direct LLM response, no tools |
| `out_of_scope` | "Play me a song" | Catalog-aware redirect |

**Signal 2: Domain Relevance** (0.0 to 1.0) — Is this about our product catalog?

This is the first routing gate. Queries scoring below 0.5 are redirected immediately with a helpful message listing what the assistant *can* help with. This prevents the system from wasting expensive ReACT iterations on questions like "What's the weather?" or "Tell me a joke."

- **0.7-1.0 (High):** "Price of UltraWasher 8262" — clearly about products
- **0.4-0.6 (Medium):** "I need something for cleaning" — could be product-related
- **0.0-0.3 (Low):** "Play me a song" — clearly not about products

**Signal 3: Confidence** (0.0 to 1.0) — How sure is the classifier?

When confidence is below 0.8 and the query is ambiguous, the system asks a clarification question instead of guessing. The clarification options are **context-aware** — if the user mentions cleaning, the options are RoboCleaner, SuperVac, and UltraWasher, not generic intents.

### Previous Turn Awareness

The classifier receives the **previous turn's intent and entities** in the prompt. This is how it detects follow-ups. When the user says "What about the warranty?" after a product discussion, the classifier sees the previous intent was `product_inquiry` and the previous entities were product names, so it correctly assigns `follow_up` instead of treating it as an ambiguous new query.

### Short-Circuit Paths — Terminal Nodes

Not every query needs the full Reason + Quality pipeline. The classifier's signals determine whether the query takes the **normal path** (plan → ReACT → frame → reflect → deliver) or a **short-circuit path** that routes directly to END.

| Path | Node | What the Agent Decides | Confidence |
|------|------|----------------------|------------|
| Session meta-query | `handle_session_query` | "I can answer this from memory alone — no tools needed" | 1.0 |
| Out-of-scope | `handle_out_of_scope` | "This isn't about our products — redirect helpfully" | 0.5 |
| Simple intent | `handle_simple_intent` | "This is a greeting or general question — respond directly" | 0.9 / 0.5 |
| Clarification needed | `handle_clarification` | "I'm not sure what they want — ask before wasting a ReACT loop" | from state |

Each terminal node handles its own response streaming, conversation storage, output guardrails, and recommendation generation internally. They produce `token` events (word-by-word streaming), store the assistant turn to memory, fetch follow-up recommendations, and emit `response_complete` — then route directly to END, skipping the entire Reason + Quality pipeline.

*Why skip the pipeline?* A greeting doesn't need tool validation, planning, reflection, or PII redaction on tool observations. Running 6+ graph nodes for "Hello" would waste ~3 seconds of latency and multiple LLM calls. Terminal nodes are the system's way of saying "I already know how to handle this."

**User sees:** For session_query / out_of_scope / simple_intent: `token` events (word-by-word streaming) → `response_complete`. For clarification: a structured `clarification` event with selectable options and `allow_freetext: true` (not streaming text), followed by `response_complete` with `requires_clarification: true`.

---

## 4. The ReACT Loop — Thinking, Acting, and Remembering

ReACT (Reasoning + Acting) is the core reasoning engine. It is **not** a fixed "run 8 iterations" loop. It is a **dynamic loop that exits the moment the LLM decides it has enough information to answer.** The maximum of 8 iterations is a safety ceiling, not a target. Most queries finish in 1-3 iterations.

<p align="center">
  <img src="images/reasoning-02-react-loop.svg" alt="ReACT Loop" width="700">
</p>

### The Two Patterns

On every iteration, the LLM must produce exactly one of two output patterns:

**Pattern 1 — "I need more information":**

```
Thought: I need to look up the price for EcoKettle 1042.
Action: price_lookup({"product_name": "EcoKettle 1042"})
```

The agent names a tool and provides parameters. The system executes the tool and feeds the result back as an **Observation**.

**Pattern 2 — "I'm ready to answer":**

```
Thought: I have the price from the lookup.
Answer: The EcoKettle 1042 is priced at $34.99.
```

The agent provides a final answer. **The loop exits immediately.**

### A Simple Example — One Iteration

Query: **"How much does the EcoKettle cost?"**

```
Iteration 1:
  Thought: I need to look up the price for EcoKettle 1042.
  Action: price_lookup({"product_name": "EcoKettle 1042"})
  Observation: EcoKettle 1042: $34.99, in stock, 12-month warranty

  Thought: I have the price.
  Answer: The EcoKettle 1042 is priced at $34.99.
```

Loop exits after 1 iteration. This is how most queries actually behave — fast, single-tool, early exit. The plan suggested "look up the price," the LLM did exactly that, got the answer, and stopped.

### History Accumulation — How the Loop Remembers

The critical mechanism is `build_react_history()`. After each iteration, the thought, action, and observation are appended to a growing history string. On the next LLM call, the model sees **all** previous reasoning. This is what gives the loop memory across iterations.

![History Growth](images/reasoning-03-history-growth.svg)

**Multi-step example:**

Query: **"What's the warranty on SmartLamp 7700 and how much does it cost?"**

**Iteration 1:** The LLM has the plan ("1. Check warranty 2. Look up price") and decides:

```
Thought: I need to check the warranty for SmartLamp 7700 first, as the plan suggests.
Action: warranty_check({"product_name": "SmartLamp 7700"})
```

Tool Service calls PostgreSQL, returns:

```
Observation: SmartLamp 7700: 18-month warranty, manufactured 2024-01-15, price $89.99
```

**Iteration 2:** The LLM now sees Iteration 1's full record in its history. It notices the warranty check already returned the price:

```
Thought: I now have both the warranty (18 months) and price ($89.99) from the
         warranty check. I don't need a separate price_lookup call.
Answer: The SmartLamp 7700 is priced at $89.99 and comes with an 18-month
        manufacturer's warranty starting from January 15, 2024.
```

**Loop exits after 2 iterations.** The plan suggested 2 tool calls, but the LLM was smart enough to realize one tool returned both pieces of data. This is why the loop is dynamic — the LLM decides when it has enough, not the code.

### What the LLM Sees

Each iteration, the LLM receives:

| Prompt Section | Content | Purpose |
|----------------|---------|---------|
| **System prompt** | Tool descriptions + rules + output format | Tells the LLM what tools exist and how to format responses |
| **Reflexion insights** | Past learnings from failures (e.g., "Always search before checking warranty") | Prevents repeating past mistakes |
| **Plan** | Execution steps from `generate_plan` (e.g., "1. Check warranty 2. Look up price") | Gives the LLM a roadmap so it doesn't wander |
| **Memory context** | Structured conversation history (§2a) | Gives awareness of what was already discussed |
| **Query** | The (rewritten) user question | What to answer |
| **History** | All previous Thought/Action/Observation triplets | Accumulated knowledge from prior iterations |

Two key rules are embedded in the system prompt: **"Trust the rewritten query"** — the ReACT agent uses product names directly from the query without second-guessing them, because the rewriter (§2c) has already resolved references. **"Answer with partial data rather than asking for clarification"** — if tool results are incomplete, the agent provides what it found rather than stalling.

The **history** section is what makes the loop work. Each iteration builds on everything that came before. The LLM doesn't re-read the database — it sees the tool results from previous iterations and reasons about what it still needs.

### What Controls Loop Termination

| Exit Condition | What Happens |
|----------------|--------------|
| LLM outputs `Answer:` | Loop breaks immediately — the normal, happy path |
| LLM outputs neither Action nor Answer | Raw output treated as answer, loop breaks |
| 8 iterations exhausted | Force-generates an answer from collected observations |
| 120-second timeout exceeded | Returns a timeout message |

The 120-second timeout is a hard safety net. In practice, most queries complete well within this — a single-tool query takes 2-4 seconds total, and a complex multi-tool query takes 6-12 seconds.

*Why dynamic termination?* LLM cost scales linearly with iterations. A 1-iteration query uses a single LLM call and a single tool execution, while an 8-iteration query uses eight of each. Dynamic exit means simple queries are fast and cheap, while complex queries get as many iterations as they need — up to the safety ceiling.

---

## 5. Self-Correction — When the Agent Makes a Mistake

The ReACT loop has five built-in recovery paths. None of them crash the loop. They all produce an **Observation** that guides the LLM to fix its own mistake on the next iteration.

![Self-Correction](images/reasoning-04-self-correction.svg)

### The Five Recovery Paths

| Error | What the LLM Sees as Observation | Typical Self-Correction |
|-------|----------------------------------|------------------------|
| **Wrong parameter name** | `"Parameter validation error: Missing required field 'product_name'"` | LLM reads the error, fixes the field name |
| **Invalid parameter format** | `"Parameter validation error: 'top_k' must be an integer"` | LLM adjusts the format |
| **Unknown tool name** | `"Unknown tool: warrnty_check. Available tools: warranty_check, price_lookup..."` | LLM sees the correct spelling |
| **Tool execution fails** | `"Tool execution failed: Product not found"` | LLM tries a different search term or tool |
| **Incomplete tool result** | Enriched observation: `"Result contains price but no warranty data. Consider using warranty_check."` | LLM makes an additional tool call |

### Concrete Failure → Recovery Trace

Query: **"What's the warranty on RoboCleaner 3000?"**

The agent has already completed Iterations 1-2 for other sub-tasks. Now it needs the warranty:

```
Iteration 3:
  History: [Iteration 1 + 2 results already visible]
  Thought: I need to check the warranty for RoboCleaner.
  Action: warranty_check({"product": "RoboCleaner 3000"})
  Observation: "Parameter validation error: Missing required field 'product_name'.
               Expected parameters: {'product_name': {'type': 'string', 'required': true}}.
               Please fix the parameters and try again."

Iteration 4:
  History: [Iteration 1 + 2 + 3 results, including the error]
  Thought: I used the wrong parameter name 'product' — the field is 'product_name'.
  Action: warranty_check({"product_name": "RoboCleaner 3000"})
  Observation: RoboCleaner 3000: 36-month warranty from Feb 2024, coverage includes
               motor and battery replacement.
```

The LLM sees the error in Iteration 3's history, identifies the exact problem (wrong parameter name), and fixes it in Iteration 4. This self-correction costs one extra iteration but requires no human intervention.

*Why errors as observations?* The alternative — retrying from scratch — would discard all accumulated context from previous iterations. By treating the error as an observation, the LLM preserves its full reasoning history and only needs to fix the specific mistake. The error message itself contains the fix (the correct field name and expected schema), so the LLM has everything it needs.

---

## 6. Multi-Agent Orchestration — Divide and Conquer

When a query touches multiple domains (e.g., "Compare the warranty of AirPurifier 2200 with SuperVac 4000"), the `generate_plan` node sets `needs_multi_agent: true` and lists specialist agents. The `route_after_planning` edge routes to the `run_multi_agent` node, which runs **multiple shorter loops in sequence**.

![Multi-Agent Orchestration](images/reasoning-07-multi-agent.svg)

### How It Differs from Single-Agent

| Aspect | Single Agent | Multi-Agent |
|--------|-------------|-------------|
| **Max iterations** | 8 per loop | 4 per specialist |
| **System prompt** | Generic | Specialized per agent |
| **Tool bias** | All tools equal | Preferred tools listed first |
| **Output** | Direct answer | Per-specialist answer, then synthesized |

### The Three Specialist Agents

| Agent | Focus | Preferred Tools |
|-------|-------|-----------------|
| `product_specialist` | Features, specifications | `product_search`, `price_lookup` |
| `warranty_specialist` | Warranty policies, coverage | `warranty_check` |
| `comparison_specialist` | Multi-dimension comparison | `product_search`, `price_lookup`, `product_compare` |

**Hardcoded limits:** Each specialist runs at most **4 iterations** (`max_sub_iterations = 4`). A single query dispatches at most **3 specialists** (`MULTI_AGENT_MAX_AGENTS = 3`).

### The Synthesis Step

After all specialists finish, a final LLM call combines their outputs:

```
Specialist outputs:
[warranty_specialist]: AirPurifier has 24 months, SuperVac has 12 months.
[comparison_specialist]: AirPurifier costs more but offers 2x longer coverage.

→ Synthesized: "The AirPurifier 2200 offers significantly longer warranty coverage
   at 24 months compared to the SuperVac 4000's 12-month warranty..."
```

**Synthesis fallback:** If the synthesis LLM call fails, results are concatenated with agent labels (e.g., `"warranty_specialist: ..."` + `"comparison_specialist: ..."`). The user still gets the data, just without a polished narrative.

*Why sequential dispatch, not parallel?* Simplicity and error isolation. If the warranty specialist fails, the comparison specialist still runs with whatever data is available. Parallel execution would require coordination logic for partial failures — cancel-or-wait decisions, shared state locks, and merge strategies for incomplete results. Sequential also means each specialist's `agent_started` / `agent_complete` events arrive in a predictable order, making the user experience easy to follow.

---

## 7. From Raw Answer to Final Response

Between the ReACT loop producing a raw answer and the user seeing a polished response, two nodes transform and protect the output.

### 7a. Response Framing — `frame_response`

The `frame_response` node (`response_framer.py`) transforms the raw ReACT monologue into a polished, user-facing response. A single LLM call at **temperature 0.2** (deterministic framing, not creative writing) produces a JSON object with three fields:

| Field | Content |
|-------|---------|
| `text` | The polished response — internal reasoning stripped, facts preserved |
| `confidence` | 0.0-1.0 score reflecting how well the tools answered the question |
| `sources` | Product names and data sources used |

**Fallback behavior:**

| Condition | Result |
|-----------|--------|
| `final_answer` is empty | `"I'm sorry, I couldn't find an answer to your question."` with confidence **0.3** |
| LLM framing call fails | Raw answer used directly with confidence **0.7** |

*Why a separate LLM call?* The ReACT answer is internal reasoning. It contains thoughts like "I now have both warranties" and "The warranty check already returned the price" — useful for the agent's own loop, confusing for the user. Response framing is the translation layer between agent-think and human-speak. It also assigns a calibrated confidence score, which downstream nodes use for quality gating.

### 7b. Output Guardrails — `check_output_guardrails`

The `check_output_guardrails` node (`output_guardrails.py`) applies PII redaction to the framed response. Unlike input guardrails (§2b) which **block**, output guardrails **redact** — they replace detected PII patterns with safe placeholders:

| PII Type | Pattern | Replacement |
|----------|---------|-------------|
| Email | `user@example.com` | `[EMAIL REDACTED]` |
| Phone | `555-123-4567` | `[PHONE REDACTED]` |
| SSN | `123-45-6789` | `[SSN REDACTED]` |
| Credit card | `4111 1111 1111 1111` | `[CARD REDACTED]` |

If any redactions occur, the node emits a `guardrail_sanitized` event listing the types of PII that were redacted.

**Placement matters:** Output guardrails run **after reflection** (§8). This is deliberate. The refiner LLM receives raw tool observations that might contain PII (e.g., a tool returns a customer's email as part of order details). Even if the original framed response was clean, a refinement could introduce PII from the observation data. Output guardrails catch this at the last possible moment before delivery.

---

## 8. Reflection — Fixing the Current Response

After the response is framed (§7a), the `run_reflection` node asks: **"Is this response actually good?"** Reflection is a post-processing quality gate that can catch and fix problems before the user sees the response.

<p align="center">
  <img src="images/reasoning-05-reflection-reflexion.svg" alt="Reflection and Reflexion" width="500">
</p>

### The Two Roles

Reflection uses two distinct LLM calls, each with a different job:

**The Evaluator** scores the response on five criteria:

| Criterion | What It Measures | Low Score Example |
|-----------|-----------------|-------------------|
| **Completeness** | Does it fully answer the question? | User asked to compare two products but only one was discussed |
| **Accuracy** | Is it factually correct per tool results? | Response says warranty is 12 months but tool returned 6 |
| **Relevance** | Is it focused on what was asked? | Response includes unsolicited product recommendations |
| **Clarity** | Is it clear and easy to understand? | Response is disorganized, mixing unrelated facts |
| **Actionability** | Does it give useful next steps? | Response states facts but offers no follow-up options |

The evaluator produces an `overall_score` (0.0 to 1.0), a list of `issues`, and a `needs_refinement` flag.

**The Refiner** takes the critique and improves the response. Crucially, the refiner receives the **raw tool observations** from the ReACT loop — the actual data returned by every tool call. Even if the ReACT answer missed some data, the tool observations contain it. This is the key mechanism that makes reflection powerful: the refiner doesn't need to re-run tools, it just needs to look at the data that was already fetched.

### The Loop Control

```
for iteration in 1..2:
    score = evaluate(response)
    if score >= 0.75 → PASS (response is good enough)
    if not needs_refinement → ACCEPT as-is
    response = refine(response, critique, tool_observations)

After 2 iterations → use whatever we have
```

Every failure mode defaults to **pass-through**. If the evaluator LLM call fails, the loop breaks and the current response is kept. If the evaluator returns unparseable JSON, the score defaults to 0.8 with `needs_refinement: false` (response passes). If the refiner fails, the previous version is kept. Reflection can only improve a response, never block delivery.

### Concrete Example

Query: "What features does the MegaBlender 9100 have and is it in stock?"

The ReACT loop checked features but forgot to look up stock status. The framed answer discusses blending modes and power but says nothing about availability.

```
Evaluation 1:
  completeness: 0.4   ← stock status missing
  accuracy: 1.0       ← feature details are correct
  overall_score: 0.55  ← below 0.75 threshold
  issues: ["Stock availability not addressed"]
  needs_refinement: true

Refinement 1:
  The refiner sees the tool observations — which include stock data from the
  product_search result. It incorporates this into the response.
  Produces: "The MegaBlender 9100 features 12-speed blending... Currently in stock."

Evaluation 2:
  overall_score: 0.91  ← above 0.75 → PASS
```

The user sees the complete response, not the partial one.

*Why is Reflection separate from Reflexion (§9)?* Reflection has a **single-request lifecycle**: evaluate → maybe refine → done. It answers "is this response good?" Reflexion has a **cross-session lifecycle**: store insight → retrieve months later. It answers "how can I avoid this failure in the future?" Combining them would conflate two different concerns with different storage, retrieval, and timing characteristics.

---

## 9. Reflexion — Learning From Failures Across Sessions

Reflection fixes the **current** response. Reflexion learns from failures to improve **future** responses. They are architecturally independent systems.

### The Write Path (Storing Lessons)

After the response is delivered, the `store_reflexion` node checks: was the **original** reflection score (before any refinement) below 0.7? If yes, the agent failed to produce a good answer on the first try. A dedicated LLM call analyzes what went wrong:

```
Input:
  Query: "What warranty does ProductX have?"
  Original score: 0.45
  Issues: ["Product not found", "Response was generic"]

Output (stored to TimescaleDB):
  summary: "Always use product_search first to get the exact product name,
            then call warranty_check with the matched name"
  key_topics: ["warranty", "product_search", "ProductX"]
  metadata.intent: "warranty_question"
```

This insight is **permanent** — stored as an immutable episodic memory in TimescaleDB with `event_type = "reflexion_insight"`.

**Resolution status tracking:** Each insight is marked as `"resolved"` if the refinement improved the score (refined > original), or `"unresolved"` if it didn't. Over time, unresolved insights highlight systemic issues — problems that reflection alone can't fix and may require code changes or prompt engineering.

### The Read Path (Applying Lessons)

At the very start of the `run_react_loop` node (before the first iteration), the system fetches up to 3 relevant past insights and injects them into the system prompt:

```
Learnings from past interactions (use these to improve your response):
- Always use product_search first to get the exact product name,
  then call warranty_check with the matched name
- When comparing warranties, check all products before generating the answer
```

The LLM sees these learnings before its first Thought. They influence tool selection and reasoning order.

*Why per-customer insights?* Insights are stored with `customer_id`. Different customers may have different interaction patterns — a returning customer who always asks about warranties benefits from warranty-specific learnings, while a new customer comparing prices benefits from comparison-specific ones. This keeps the insight pool relevant rather than diluting it with unrelated learnings.

### Why This Matters

Without Reflexion, the agent would make the same mistakes repeatedly. With it, the agent builds a persistent memory of what works and what doesn't. A mistake in Session 1 prevents the same mistake in Session 50.

| Session | Without Reflexion | With Reflexion |
|---------|-------------------|----------------|
| Session 1 | Calls `warranty_check("ProductY")` directly → fails (wrong name) | Same failure, but insight is stored |
| Session 2 | Same failure pattern repeats | Sees insight: "search first, then check warranty" → calls `product_search` first → succeeds |

---

## 10. Evaluation Storage — Measuring Quality Over Time

The `store_evaluation` node (`evaluation_storage.py`) records structured metrics for every query that passes through the Reason + Quality pipeline. This is the system's audit trail and improvement signal.

### What's Stored

| Metric | Source | Example Value |
|--------|--------|--------------|
| `query` | The (rewritten) user query | "How much does the EcoKettle 1042 cost?" |
| `intent` | From intent classification | "price_check" |
| `confidence` | From response framing | 0.92 |
| `reflection_score` | Original score from evaluator | 0.88 |
| `tools_used` | Tool names from ReACT loop | ["price_lookup"] |
| `reasoning_steps` | Number of ReACT iterations | 1 |
| `latency_ms` | Wall-clock time from start to storage | 3200 |
| `response_length` | Character count of final response | 287 |

Records are stored as immutable episodic memory in TimescaleDB with `event_type = "evaluation_record"`. The storage call is **non-blocking** — if TimescaleDB is unavailable, the failure is logged and swallowed. A metrics failure must never block response delivery.

*Why store evaluations?* Without measurement, there's no way to know if the system is improving. Evaluation records answer questions like: "What's the average latency for warranty queries?" "Which intents have the lowest confidence?" "Are reflection scores trending upward after we added new tool descriptions?" See [README.md §12 — Data Storage](README.md#12-data-storage--timescaledb) for the TimescaleDB schema.

---

## 11. Recommendations — What Should the User Ask Next?

After every response, the recommendation engine generates exactly 3 contextual follow-up suggestions. These are **anchored to what the user is currently discussing**, not random product suggestions.

<p align="center">
  <img src="images/reasoning-08-recommendation.svg" alt="Recommendation Engine" width="500">
</p>

### The Core Idea: Focus-Anchored Intent Strategy

The engine anchors every suggestion to the **current product** and uses the **current intent** to decide what aspect to suggest next:

| If the User Just Asked About... | Slot 1 Suggests | Slot 2 Suggests |
|--------------------------------|-----------------|-----------------|
| Product details (`product_inquiry`) | Warranty on that product | Price of that product |
| Price (`price_check`) | Warranty on that product | Compare with similar-priced alternatives |
| Warranty (`warranty_question`) | Price of that product | Compare warranty across brands |
| Comparison (`comparison`) | Features of that product | Price of that product |

**Slot 3** adds cross-user intelligence: "Users who asked about RoboCleaner 3120 also explored PowerDrill 5641." This is computed from actual session data across all customers — products that frequently co-occur in the same conversations.

### Follow-Up Intent Resolution

When the current intent is `follow_up`, the system resolves to the **previous** non-follow_up intent. If the user said "Tell me more" after a `price_check`, the recommendations use the `price_check` strategy (warranty + alternatives), not a generic fallback.

### Cold Start — When There's No Conversation Yet

At session start, the system cascades through four tiers:

| Tier | Condition | Strategy |
|------|-----------|----------|
| **1C** | Returning customer with episodic memory | "Continue where you left off: {last_topic}" |
| **1A** | Platform has usage data | Most popular products by unique customer count |
| **1B** | No popular products yet | Most expensive product per brand (premium showcase) |
| **Generic** | Nothing above worked | Brand names and price ranges from catalog |

---

## 12. Putting It All Together — Two Complete Traces

### Trace A: Simple Query — "How much does the EcoKettle cost?"

This trace shows the shortest path through the full pipeline — a single-tool, single-iteration query with no errors and no refinement needed.

**Understand Phase:**

```
load_context
  → Fetches 0 turns (new session), memory_context = "No previous conversation."
  → previous_intent = "", previous_entities = ""
  → Stores user turn to memory
  Events: (none)

check_input_guardrails
  → Length: 33 chars (< 2000) ✓
  → Injection patterns: no matches ✓
  → PII patterns: no matches ✓
  → Result: safe, continue
  Events: (none)

rewrite_query
  → No history turns → returns original query unchanged (no LLM call)
  → query = "How much does the EcoKettle cost?"
  Events: (none)

classify_intent
  → LLM call (temp=0.1):
    intent: "price_check"
    confidence: 0.95
    domain_relevance: 0.9
    needs_clarification: false
  → Routing: confidence 0.95 ≥ 0.8, domain_relevance 0.9 ≥ 0.5 → Normal path
  Events: (none)
```

**Reason Phase:**

```
generate_plan
  → LLM call (temp=0.2):
    needs_multi_agent: false
    plan_steps: [{"goal": "Look up price for EcoKettle", "suggested_tool": "price_lookup"}]
  → Routing: single-agent ReACT
  Events: (none)

run_react_loop
  Iteration 1:
    Thought: I need to look up the price for EcoKettle.
    Action: price_lookup({"product_name": "EcoKettle 1042"})
    Observation: EcoKettle 1042: $34.99, in stock, 12-month warranty

    Thought: I have the price. The EcoKettle 1042 costs $34.99.
    Answer: The EcoKettle 1042 is priced at $34.99. It's currently in stock
            and comes with a 12-month warranty.
  → Loop exits after 1 iteration (Answer pattern detected)
  Events: agent_thinking
```

**Quality Phase:**

```
frame_response
  → LLM call (temp=0.2): produces polished text, confidence 0.93,
    sources ["EcoKettle 1042"]
  Events: (none)

run_reflection
  Evaluation 1:
    completeness: 0.95, accuracy: 1.0, relevance: 1.0, clarity: 0.95
    overall_score: 0.92 → ≥ 0.75 → PASS (no refinement needed)
  Events: reflection_evaluating, reflection_critique

check_output_guardrails
  → No PII detected → no-op
  Events: (none)

store_reflexion
  → reflection_score 0.92 ≥ 0.7 → no insight stored (agent did well)
  Events: (none)

store_evaluation
  → Stored: intent=price_check, confidence=0.93, latency_ms=3200,
    tools_used=[price_lookup], reasoning_steps=1
  Events: (none)

deliver_response
  → Streams tokens word-by-word + 3 recommendations:
    1. "What's the warranty on the EcoKettle 1042?"
    2. "Compare EcoKettle with other kitchen appliances"
    3. "Users who asked about EcoKettle also explored MegaBlender 9100"
  Events: token (×N), response_complete
```

**Summary:** 1 tool call, 4 LLM calls (classify + plan + react + frame) + 1 LLM call (reflection evaluate) = 5 total. ~3-4 seconds end-to-end.

---

### Trace B: Failure Recovery — "Compare the warranty of UltraWasher 8262 with RoboCleaner 3000"

This trace shows the system catching and fixing an incomplete answer, then learning from the failure.

**Understand Phase:**

```
load_context
  → Fetches 4 turns (returning customer), builds structured memory context
  → previous_intent = "product_inquiry", previous_entities = "product_search"
  Events: (none)

check_input_guardrails
  → Length: 64 chars (< 2000) ✓, no injection, no PII → safe
  Events: (none)

rewrite_query
  → Query already has explicit product names → LLM returns query unchanged
  Events: (none)

classify_intent
  → intent: "comparison", confidence: 0.92, domain_relevance: 0.95
  → Routing: Normal path
  Events: (none)
```

**Reason Phase:**

```
generate_plan
  → needs_multi_agent: true
  → specialist_agents: [warranty_specialist, comparison_specialist]
  Events: (none)

run_multi_agent

  warranty_specialist (max 4 iterations):
    Iteration 1:
      Action: warranty_check({"product_name": "UltraWasher 8262"})
      Observation: 24 months from Jan 2024
    Iteration 2:
      Action: warranty_check({"product_name": "RoboCleaner 3000"})
      Observation: 36 months from Feb 2024
    Iteration 3:
      Answer: UltraWasher has 24 months, RoboCleaner has 36 months.
    Events: agent_started, agent_complete

  comparison_specialist (max 4 iterations):
    Iteration 1:
      Action: product_compare({"product_names": ["UltraWasher 8262", "RoboCleaner 3000"]})
      Observation: Feature comparison table with prices, warranties, descriptions
    Iteration 2:
      Answer: RoboCleaner is more expensive but offers 12 months more warranty.
    Events: agent_started, agent_complete

  Synthesis LLM call → combines both specialist outputs
  Events: (none)
```

**Quality Phase — where the failure is caught:**

```
frame_response
  → LLM call: produces framed response, confidence 0.85
  → But the framed response focuses on price differences and only
    mentions warranty briefly for UltraWasher — the comparison angle
    on warranty duration is understated
  Events: (none)

run_reflection
  Evaluation 1:
    completeness: 0.3  ← warranty comparison not clearly presented
    accuracy: 1.0      ← facts are correct
    relevance: 0.7     ← some off-topic price details
    overall_score: 0.52 ← below 0.75 → needs refinement
    issues: ["Warranty comparison not clearly presented despite being the
             primary request", "Response emphasizes price over warranty"]
    needs_refinement: true
  Events: reflection_evaluating, reflection_critique

  Refinement 1:
    The refiner receives the raw tool observations — both warranty_check
    results and the full comparison table. It restructures the response
    to lead with warranty comparison.
    Produces: "The RoboCleaner 3000 offers significantly longer warranty
    coverage at 36 months compared to the UltraWasher 8262's 24-month
    warranty. That's 12 additional months of coverage..."
  Events: reflection_refining

  Evaluation 2:
    overall_score: 0.89 ← above 0.75 → PASS
  Events: reflection_evaluating, reflection_critique

check_output_guardrails
  → No PII detected
  Events: (none)

store_reflexion
  → original_score 0.52 < 0.7 → generates insight:
    summary: "When the user asks to compare warranties, structure the
    response with warranty details as the primary focus"
    key_topics: ["warranty", "comparison", "UltraWasher", "RoboCleaner"]
    resolution_status: "resolved" (refined_score > original_score)
  Events: reflexion_learning

store_evaluation
  → Stored: intent=comparison, confidence=0.89, latency_ms=11800,
    tools_used=[warranty_check, warranty_check, product_compare],
    reasoning_steps=5, reflection_score=0.52
  Events: (none)

deliver_response
  → Streams the refined response + 3 recommendations:
    1. "What's the price of RoboCleaner 3000?"
    2. "Compare warranty options across brands"
    3. "Users who asked about RoboCleaner 3000 also explored PowerDrill 5641"
  Events: token (×N), response_complete
```

**Summary:** 3 tool calls, 8+ LLM calls (classify + plan + 2× specialist react + synthesis + frame + 2× evaluate + 1× refine + reflexion insight) = ~11 total. ~10-12 seconds end-to-end. The user sees the complete, well-structured warranty comparison — not the initial response that buried the warranty data.

---

## Key Takeaways

1. **The LLM never touches the database directly.** It can only reason, request tool calls, and interpret results. This eliminates hallucination of product data.

2. **The loop is dynamic, not fixed.** The LLM exits the moment it has enough information. Most queries need 1-3 iterations, not 8.

3. **Errors are observations, not exceptions.** A wrong parameter name becomes a learning signal for the next iteration, not a crash.

4. **History accumulates across iterations.** Each step sees all previous steps, giving the LLM memory within the loop.

5. **Reflection fixes now, Reflexion fixes forever.** The evaluator catches problems in the current response. Persistent insights prevent the same mistakes in future sessions.

6. **Recommendations follow the user's focus.** Suggestions are anchored to the current product and intent, not random exploration.

7. **Every failure mode defaults to pass-through.** No single component failure can block response delivery. The system degrades gracefully at every step.

8. **Guard early, guard late.** Input guardrails prevent wasted computation (block before any LLM call). Output guardrails prevent data leakage (redact after reflection). Both use regex for speed.

9. **Measure everything.** Evaluation storage captures latency, confidence, and quality scores for every query, enabling data-driven improvement over time.

---

_Nova-LangGraph AI Agent — Reasoning Process Documentation_
