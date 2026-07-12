"""Memory agents: recall (read side, runs first) and store (write side,
runs last). See design doc section 6.
"""
from langchain_core.runnables import RunnableConfig

from agentic.state import TicketState
from agentic.tools.logger import decision_logger
from agentic.tools.memory_tools import (
    persist_ticket_turn,
    recall_user_context,
    store_user_memory,
)


def memory_recall_agent(state: TicketState, config: RunnableConfig) -> dict:
    """Load long-term memory for the customer at the start of a run."""
    user_info = state.get("user_info", {})
    external_user_id = user_info.get("external_user_id", "")
    result = recall_user_context(external_user_id, account_id=state["account_id"])

    lines = []
    for m in result.get("memories", []):
        lines.append(f"- [{m['kind']}] {m['content']}")
    for t in result.get("past_tickets", []):
        if t["ticket_id"] != state.get("ticket_id"):
            lines.append(f"- [past ticket, {t['status']}] {t['issue_type'] or 'unclassified'}: "
                         f"{(t['first_message'] or '')[:80]}")
    context = "\n".join(lines) if lines else ""

    decision_logger.log(state["ticket_id"], "memory_recall", "memory",
                        {"context_items": len(lines)})
    return {
        "long_term_context": context,
        "decisions": [f"memory_recall: loaded {len(lines)} context item(s) for returning customer"
                      if lines else "memory_recall: new customer, no prior context"],
    }


def memory_store_agent(state: TicketState, config: RunnableConfig) -> dict:
    """Persist the turn: conversation history, ticket status, and
    long-term memory records (resolutions + detected preferences)."""
    user_info = state.get("user_info", {})
    external_user_id = user_info.get("external_user_id", "")
    c = state.get("classification")
    status = state.get("resolution_status", "in_progress")
    final_message = state["messages"][-1].content if state.get("messages") else ""

    # 1. Persist conversation turn + ticket metadata (persistent history)
    persist_ticket_turn(state["ticket_id"], role="ai", content=final_message,
                        status=status, issue_type=c.issue_type if c else None)

    # 2. Long-term memory: store the resolution summary
    if c is not None:
        store_user_memory(external_user_id, "resolution",
                          f"Ticket {state['ticket_id'][:8]} ({c.issue_type}/{c.intent}) was {status}. "
                          f"Issue: {state['messages'][0].content[:100] if state.get('messages') else ''}",
                          account_id=state["account_id"])

    # 3. Long-term memory: naive preference detection from the customer's text
    first_user_text = state["messages"][0].content.lower() if state.get("messages") else ""
    for marker in ("i prefer", "i love", "i like", "my favorite", "my favourite"):
        if marker in first_user_text:
            start = first_user_text.index(marker)
            store_user_memory(external_user_id, "preference",
                              state["messages"][0].content[start:start + 120],
                              account_id=state["account_id"])
            break

    decision_logger.log(state["ticket_id"], "memory_store", "resolution",
                        {"final_status": status})
    return {"decisions": [f"memory_store: persisted turn, status={status}"]}
