"""UDA-Hub workflow orchestration - built FROM SCRATCH as a LangGraph
StateGraph (the prebuilt sample that shipped with the starter is not
used, per the project instructions).

Graph (Supervisor pattern, see agentic/design/architecture.md):

    START -> memory_recall -> classifier -> supervisor
        supervisor -(conditional)-> knowledge_agent | resolver_agent | escalation_agent
        knowledge_agent -(conditional)-> memory_store | escalation_agent
        resolver_agent  -(conditional)-> memory_store | escalation_agent
        escalation_agent -> memory_store -> END

Short-term memory: InMemorySaver checkpointer keyed by thread_id
(= ticket_id). Long-term memory: UserMemory + TicketMessage tables in
the core database (see agentic/tools/memory_tools.py).
"""
import uuid
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph

from agentic.agents import (
    classifier_agent,
    escalation_agent,
    knowledge_agent,
    memory_recall_agent,
    memory_store_agent,
    resolver_agent,
    route_from_supervisor,
    supervisor_agent,
)
from agentic.config import DEFAULT_ACCOUNT_ID, get_llm
from agentic.state import TicketState
from agentic.tools.logger import decision_logger

load_dotenv()


def route_after_worker(state: TicketState) -> str:
    """Conditional router after knowledge/resolver: either the ticket is
    done (memory_store) or it needs the escalation agent first."""
    return state.get("next_agent", "memory_store")


def create_workflow():
    """Build the UDA-Hub multi-agent graph from scratch."""
    workflow = StateGraph(TicketState)

    workflow.add_node("memory_recall", memory_recall_agent)
    workflow.add_node("classifier", classifier_agent)
    workflow.add_node("supervisor", supervisor_agent)
    workflow.add_node("knowledge_agent", knowledge_agent)
    workflow.add_node("resolver_agent", resolver_agent)
    workflow.add_node("escalation_agent", escalation_agent)
    workflow.add_node("memory_store", memory_store_agent)

    workflow.set_entry_point("memory_recall")
    workflow.add_edge("memory_recall", "classifier")
    workflow.add_edge("classifier", "supervisor")

    workflow.add_conditional_edges("supervisor", route_from_supervisor, {
        "knowledge_agent": "knowledge_agent",
        "resolver_agent": "resolver_agent",
        "escalation_agent": "escalation_agent",
    })
    workflow.add_conditional_edges("knowledge_agent", route_after_worker, {
        "memory_store": "memory_store",
        "escalation_agent": "escalation_agent",
    })
    workflow.add_conditional_edges("resolver_agent", route_after_worker, {
        "memory_store": "memory_store",
        "escalation_agent": "escalation_agent",
    })
    workflow.add_edge("escalation_agent", "memory_store")
    workflow.add_edge("memory_store", END)

    return workflow.compile(checkpointer=InMemorySaver())


# The compiled orchestrator imported by 03_agentic_app.ipynb
orchestrator = create_workflow()


def process_ticket(ticket_text: str, external_user_id: str, name: str = "",
                   channel: str = "chat", ticket_id: Optional[str] = None,
                   account_id: str = DEFAULT_ACCOUNT_ID,
                   urgency_hint: str = None, verbose: bool = True) -> Dict[str, Any]:
    """Convenience entry point: run one ticket (or a follow-up message on
    an existing ticket_id) through the workflow and return a summary."""
    from agentic.tools.memory_tools import persist_ticket_turn
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sqlalchemy import create_engine
    from agentic.config import CORE_DB_URL
    from data.models import udahub
    from utils import get_session

    is_followup = ticket_id is not None
    ticket_id = ticket_id or str(uuid.uuid4())

    # Ensure the ticket exists in the core DB (persistent history)
    engine = create_engine(CORE_DB_URL, echo=False)
    with get_session(engine) as session:
        user = session.query(udahub.User).filter_by(
            account_id=account_id, external_user_id=external_user_id).first()
        if user is None:
            user = udahub.User(user_id=str(uuid.uuid4()), account_id=account_id,
                               external_user_id=external_user_id, user_name=name or external_user_id)
            session.add(user)
        if not is_followup:
            session.add(udahub.Ticket(ticket_id=ticket_id, account_id=account_id,
                                      user_id=user.user_id, channel=channel))
            session.add(udahub.TicketMetadata(ticket_id=ticket_id, status="open",
                                              tags=urgency_hint or ""))
    persist_ticket_turn(ticket_id, role="user", content=ticket_text)

    initial_state = {
        "messages": [HumanMessage(content=ticket_text)],
        "account_id": account_id,
        "ticket_id": ticket_id,
        "user_info": {"external_user_id": external_user_id, "name": name,
                      "channel": channel, "urgency_hint": urgency_hint},
        "long_term_context": "",
        "classification": None,
        "retrieved_articles": [],
        "knowledge_confidence": 0.0,
        "resolution_status": "in_progress",
        "next_agent": "",
        "tools_used": [],
        "decisions": [],
    }
    config = {"configurable": {"thread_id": ticket_id, "llm": get_llm()}}

    try:
        final_state = orchestrator.invoke(initial_state, config=config)
    except Exception as e:
        decision_logger.log(ticket_id, "workflow", "error", {"error": str(e)})
        raise

    c = final_state.get("classification")
    summary = {
        "ticket_id": ticket_id,
        "classification": (f"{c.issue_type}/{c.intent} urgency={c.urgency} "
                           f"complexity={c.complexity} confidence={c.confidence}") if c else None,
        "route": [d for d in final_state.get("decisions", []) if d.startswith("supervisor")],
        "knowledge_confidence": final_state.get("knowledge_confidence"),
        "tools_used": final_state.get("tools_used", []),
        "resolution_status": final_state.get("resolution_status"),
        "response": final_state["messages"][-1].content if final_state.get("messages") else "",
        "decisions": final_state.get("decisions", []),
    }
    if verbose:
        print(f"TICKET {ticket_id[:8]} | {summary['classification']}")
        for d in summary["decisions"]:
            print(f"  * {d}")
        print(f"  STATUS: {summary['resolution_status']} | tools: {summary['tools_used']}")
        print(f"  RESPONSE: {summary['response'][:400]}")
        print("-" * 70)
    return summary
