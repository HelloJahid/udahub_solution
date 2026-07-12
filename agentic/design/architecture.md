# UDA-Hub — Multi-Agent Architecture Design

## 1. Overview and Pattern

UDA-Hub is a Universal Decision Agent that resolves customer support tickets for client accounts (the first client is **CultPass**). The system is built on the **Supervisor pattern**: a central supervisor node examines the state produced by a classification step and decides which specialised agent handles the ticket next. Specialised agents never talk to each other directly; control always returns through graph edges defined by the supervisor's routing decision, which keeps the decision logic in exactly one place and makes every routing choice loggable and auditable.

The system is implemented as a hand-built LangGraph `StateGraph` (no prebuilt agent constructors are used for orchestration).

## 2. Architecture Diagram

```mermaid
flowchart TD
    START([START]) --> MR[memory_recall\nload long-term context]
    MR --> CL[classifier\nLLM structured output]
    CL --> SUP{supervisor\nrouting decision}
    SUP -->|informational question| KA[knowledge_agent\nRAG + confidence scoring]
    SUP -->|account / action request| RA[resolver_agent\nCultPass operation tools]
    SUP -->|low confidence or\nhigh urgency + complex| EA[escalation_agent\nsummarize for human]
    KA -->|confidence >= threshold\ngrounded answer| MS[memory_store\npersist history + memory]
    KA -->|no relevant article\nconfidence < threshold| EA
    RA -->|operation succeeded| MS
    RA -->|blocked / cannot act| EA
    EA --> MS
    MS --> END([END])
```

ASCII fallback of the same flow:

```
START -> memory_recall -> classifier -> supervisor
   supervisor -> knowledge_agent  (informational tickets)
   supervisor -> resolver_agent   (account/action tickets)
   supervisor -> escalation_agent (low confidence / urgent+complex)
   knowledge_agent -> memory_store            (confidence >= 0.45)
   knowledge_agent -> escalation_agent        (confidence <  0.45)
   resolver_agent  -> memory_store | escalation_agent
   escalation_agent -> memory_store -> END
```

## 3. Agents: Roles and Responsibilities

| Agent | Type | Role and responsibility |
|---|---|---|
| **memory_recall** | Memory agent (read side) | Loads long-term memory for the ticket's customer from the core database: previous tickets, their resolutions, and stored preferences. Injects this context into state so later agents can personalise responses for returning customers. |
| **classifier** | Classification agent | Uses the LLM with a structured-output schema (`TicketClassification`) to determine `issue_type` (technical / billing / account / reservation / general), `urgency`, `complexity`, `intent` (question vs action_request), a `confidence` score (0–1) and reasoning. Writes the classification into ticket metadata. |
| **supervisor** | Supervisor / router | The decision heart of the pattern. Deterministic, fully-logged routing rules over the classification **content and metadata**: action requests (billing/account operations) → resolver; informational questions → knowledge; classification confidence below 0.4, or high urgency combined with high complexity → escalation. Every decision is written to the structured log with its reason. |
| **knowledge_agent** | Retrieval agent (RAG) | Retrieves the most relevant knowledge-base articles for the ticket text (lexical relevance scoring over the account's `Knowledge` table), computes a retrieval **confidence score**, and either (a) drafts a customer response grounded strictly in the retrieved article content, or (b) signals escalation when no article clears the confidence threshold (0.45). |
| **resolver_agent** | Action agent (tools) | Handles operational requests using the CultPass support tools (account lookup, subscription management, reservation cancellation) through a manual LLM tool-calling loop. Returns structured tool results to the model and produces a final confirmation message. Escalates when an operation is not permitted (e.g. blocked accounts) or fails. |
| **escalation_agent** | Escalation agent | Produces a structured hand-off summary for a human agent: customer, issue, classification, what was attempted, retrieved context, and recommended next steps. Marks the ticket status `escalated`. |
| **memory_store** | Memory agent (write side) | Persists the full turn to the core database: appends the AI response to `TicketMessage` (persistent conversation history), updates `TicketMetadata` (status, issue type), and writes long-term memory records (resolution summaries and detected customer preferences) for future sessions. |

Six specialised nodes plus the supervisor satisfies (and exceeds) the required minimum of four specialised agents.

## 4. Information Flow and Decision-Making

State is a single `TicketState` (TypedDict) that flows through every node:

- `messages` — conversation messages (LangGraph `add_messages` reducer)
- `account_id`, `ticket_id`, `user_info` — ticket identity and metadata (channel, urgency hints, customer)
- `long_term_context` — text block loaded by memory_recall (past resolutions, preferences)
- `classification` — the `TicketClassification` object from the classifier
- `retrieved_articles`, `knowledge_confidence` — RAG results
- `resolution_status` — `in_progress` → `resolved` | `escalated`
- `next_agent` — the supervisor's routing decision, consumed by conditional edges
- `tools_used`, `decisions` — append-only audit trails (`operator.add` reducers)

Decision points, in order:

1. **Supervisor routing** — rule table over classification + metadata (intent, issue_type, urgency, complexity, confidence). At least one routing decision is always based on the ticket classification.
2. **Knowledge confidence gate** — retrieval confidence ≥ 0.45 → grounded answer; below → escalation. Confidence is the maximum article relevance score, normalised to 0–1.
3. **Resolver outcome gate** — successful tool operations → resolved; failed or policy-blocked operations → escalation.

## 5. Inputs and Outputs

**Inputs**
- A support ticket: natural-language text plus metadata (`account_id`, external user id, channel, optional urgency), created in the core DB (`Ticket`, `TicketMetadata`, first `TicketMessage`).
- The account's knowledge base (`Knowledge` table, ≥14 CultPass articles).
- The CultPass operational database (users, subscriptions, experiences, reservations) accessed only through tools.
- The memory store (past `TicketMessage` history and `UserMemory` records).

**Outputs**
- A final AI message: either a knowledge-grounded answer, an operation confirmation, or an escalation notice to the customer.
- Persistent artifacts: conversation history rows, updated ticket metadata (`resolved` / `escalated`), long-term memory records, and structured JSONL decision logs (agent decisions, routing choices, tool usage, outcomes — searchable via the log query helper).

## 6. Memory Design

- **State (single execution):** the `TicketState` object carries intermediate results between nodes in one run.
- **Short-term memory (session):** the graph is compiled with a checkpointer keyed by `thread_id` = `ticket_id`. Follow-up messages on the same ticket resume with full prior context; `get_state_history` allows per-thread inspection of messages and tool usage.
- **Long-term memory (cross-session):** the write-side memory agent stores resolution summaries and customer preferences in the `UserMemory` table of the core database; the read-side agent recalls them at the start of any new ticket from the same customer, enabling personalised, context-aware support across sessions.

## 7. Error Handling and Escalation Philosophy

Every tool validates inputs and returns structured `{"success": ..., "error": ...}` payloads instead of raising. Any unexpected agent failure routes the ticket to escalation rather than crashing — a support system must always terminate a ticket with either a resolution or a clean human hand-off.
