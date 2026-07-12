# UDA-Hub — Universal Decision Agent for Customer Support

UDA-Hub is a LangGraph-powered multi-agent system that reads, reasons, routes and resolves customer support tickets. The first client account is **CultPass**, a cultural-experiences subscription service.

The full architecture design (Supervisor pattern, agent roles, diagrams, decision points) lives in **`agentic/design/architecture.md`** — the implementation follows it exactly.

## Environment

- **Python version**: 3.12 (developed and verified on GitHub Codespaces)
- **Key packages** (full pinned set in `requirements.txt`): langchain 0.3.x, langchain-core 0.3.x, langchain-openai 0.3.x, langgraph 0.6.x, sqlalchemy 2.0.x, pydantic 2.x

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env    # then add your Vocareum API key to .env
```

`.env` variables: `VOCAREUM_API_KEY`, `OPENAI_API_KEY` (set both to the same Vocareum key), `OPENAI_BASE_URL` (defaults to the Vocareum proxy).

## How to run

Run the notebooks in order (each is Run-All safe):

1. **`01_external_db_setup.ipynb`** — creates and populates the CultPass database (`data/external/cultpass.db`): users (including two blocked users), subscriptions, experiences and reservations for multiple users.
2. **`02_core_db_setup.ipynb`** — creates the UDA-Hub core database (`data/core/udahub.db`): the CultPass account, the knowledge base (15 articles, enforced ≥ 14), and a sample ticket.
3. **`03_agentic_app.ipynb`** — runs the multi-agent workflow end-to-end: 9 test cases (resolution AND escalation scenarios), long-term and short-term memory demonstrations, thread inspection via `get_state_history`, and structured log searches. An optional interactive `chat_interface` cell is included (commented so Run All stays non-interactive).

The generated `.db` files are intentionally **not** committed (see project DON'Ts); the notebooks recreate them deterministically.

## Project structure

```
agentic/
├── agents/          # classifier, supervisor, knowledge, resolver, escalation, memory (recall/store)
├── design/          # architecture.md — design document + Mermaid diagram
├── tools/           # cultpass_tools (support ops), knowledge_tools (RAG), memory_tools, logger
├── config.py        # absolute paths, thresholds, shared LLM factory
├── state.py         # TicketState schema + TicketClassification structured output
└── workflow.py      # the StateGraph, built from scratch (no prebuilt agent constructors)
data/
├── core/            # udahub core DB (generated) + logs/ (structured JSONL decision logs)
├── external/        # cultpass DB (generated) + seed JSONL data incl. 15 knowledge articles
└── models/          # SQLAlchemy models (provided)
```

## Architecture in one paragraph

A ticket enters at `memory_recall`, which loads the customer's long-term context (past resolutions, preferences). The `classifier` produces a structured `TicketClassification` (issue_type, intent, urgency, complexity, confidence). The `supervisor` — the routing brain of the Supervisor pattern — applies deterministic, fully-logged rules over that classification **and** its metadata: informational questions go to the `knowledge_agent`, account/billing/reservation action requests go to the `resolver_agent`, and low-confidence or high-urgency-high-complexity tickets escalate immediately. The knowledge agent retrieves articles with confidence scoring and either answers grounded in them or escalates below the 0.45 threshold; the resolver performs operations through the CultPass tools and escalates on policy blocks (blocked accounts, refunds). Every path terminates in `memory_store`, which persists the conversation, ticket status and long-term memories.

## How the RAG works

Knowledge retrieval (`agentic/tools/knowledge_tools.py`) loads the account's articles from the core `Knowledge` table and scores each against the ticket text with weighted lexical relevance: query-token overlap against the article **title (×3)**, **tags (×2)** and **content (×1)**, normalised by distinct query tokens and capped at 1.0. The top-3 scoring articles are returned; the best score is the **retrieval confidence** used by the escalation gate (threshold 0.45). This is a deterministic, dependency-free approximation of semantic search; swapping in an embeddings vector store is the documented upgrade path.

## Memory design

- **State (one execution):** the `TicketState` TypedDict flows through every node, with `add_messages` and `operator.add` reducers accumulating messages, tool usage and decision audit trails.
- **Short-term (session):** the graph is compiled with an `InMemorySaver` checkpointer keyed by `thread_id = ticket_id`; follow-ups on the same ticket resume with full context, and any thread can be inspected with `get_state_history` (messages, tools_used).
- **Long-term (cross-session, persistent):** conversation turns are written to the `TicketMessage` table, and the `UserMemory` table (created by `memory_tools.py` in the same core DB) stores **resolution summaries** and **customer preferences**. `memory_recall` loads them at the start of any new ticket from the same customer, and agents weave that context into personalised responses.

## Structured logging

`agentic/tools/logger.py` appends every agent decision, routing choice (with reason), knowledge retrieval, tool invocation (with success/error) and outcome as JSON lines to `data/core/logs/decisions_<date>.jsonl`. `decision_logger.search_logs(ticket_id=…, agent=…, event_type=…, text=…)` makes the logs searchable; notebook 03 demonstrates the queries.

## Test cases (notebook 03)

Nine scenarios verify the routing table and both terminal outcomes: three knowledge-base resolutions (reservation how-to, subscription contents, QR-code issue), one knowledge escalation (no relevant article → confidence gate), an account lookup and a subscription pause through the tools, a blocked-account policy escalation, a refund hand-off, and a high-urgency/high-complexity metadata escalation. Each case asserts the route taken and the final status, followed by memory and logging demonstrations.
