"""Supervisor agent: the routing brain of the Supervisor pattern.

Deterministic, fully-logged routing over the classification CONTENT
(issue_type, intent) and ticket METADATA (urgency, complexity,
classification confidence) - see design doc section 4.
"""
from langchain_core.runnables import RunnableConfig

from agentic.config import CLASSIFICATION_CONFIDENCE_THRESHOLD
from agentic.state import TicketState
from agentic.tools.logger import decision_logger


def supervisor_agent(state: TicketState, config: RunnableConfig) -> dict:
    c = state.get("classification")

    if c is None:
        route, reason = "escalation_agent", "no classification available (unexpected state)"
    elif c.confidence < CLASSIFICATION_CONFIDENCE_THRESHOLD:
        route, reason = "escalation_agent", (
            f"classification confidence {c.confidence} below threshold "
            f"{CLASSIFICATION_CONFIDENCE_THRESHOLD}")
    elif c.urgency == "high" and c.complexity == "high":
        route, reason = "escalation_agent", "high urgency combined with high complexity (metadata rule)"
    elif c.intent == "action_request" and c.issue_type in ("account", "billing", "reservation"):
        route, reason = "resolver_agent", (
            f"action request on {c.issue_type} requires CultPass operation tools")
    else:
        route, reason = "knowledge_agent", (
            f"informational {c.issue_type} question - answer from the knowledge base")

    decision_logger.log(state["ticket_id"], "supervisor", "routing",
                        {"route": route, "reason": reason})
    return {"next_agent": route, "decisions": [f"supervisor -> {route}: {reason}"]}


def route_from_supervisor(state: TicketState) -> str:
    """Conditional-edge router: consume the supervisor's decision."""
    return state.get("next_agent", "escalation_agent")
