"""Classifier agent: LLM + structured output -> TicketClassification."""
from langchain_core.runnables import RunnableConfig

from agentic.state import TicketState, TicketClassification
from agentic.tools.logger import decision_logger

CLASSIFIER_PROMPT = """You are the ticket classifier for UDA-Hub, a customer support system for CultPass (a cultural experiences subscription).

Classify the support ticket below.

Categories (issue_type):
- technical: app errors, login problems, QR codes not working, crashes
- billing: charges, payments, refunds, invoices, payment methods
- account: profile changes, blocked accounts, subscription pause/cancel/reactivate
- reservation: booking, cancelling or asking about experience reservations
- general: anything else about CultPass (what's included, policies, ...)

Intent:
- question: the customer wants information (answerable from a knowledge base)
- action_request: the customer wants an operation performed on their account (cancel/pause subscription, cancel a reservation, process a refund, unblock, ...)

Also rate urgency (low/medium/high), complexity (low/medium/high), your confidence (0-1) and give one-sentence reasoning.

Domain rules for urgency and complexity:
- Account security incidents (hacked or compromised accounts, unauthorized access or charges, identity mismatches) are ALWAYS urgency=high AND complexity=high.
- A customer physically stuck at a venue right now is urgency=high.
- Simple informational questions are complexity=low.

Customer profile/context (may be empty):
{context}

Ticket conversation so far:
{conversation}
"""


def classifier_agent(state: TicketState, config: RunnableConfig) -> dict:
    llm = config["configurable"]["llm"]
    structured = llm.with_structured_output(TicketClassification)

    conversation = "\n".join(
        f"{getattr(m, 'type', 'msg')}: {m.content}" for m in state.get("messages", [])
    )
    prompt = CLASSIFIER_PROMPT.format(
        context=state.get("long_term_context") or "(none)",
        conversation=conversation or state.get("user_info", {}).get("content", ""),
    )
    classification = structured.invoke(prompt)

    decision_logger.log(state["ticket_id"], "classifier", "classification", {
        "issue_type": classification.issue_type, "intent": classification.intent,
        "urgency": classification.urgency, "complexity": classification.complexity,
        "confidence": classification.confidence, "reasoning": classification.reasoning,
    })
    return {
        "classification": classification,
        "decisions": [f"classifier: {classification.issue_type}/{classification.intent} "
                      f"(urgency={classification.urgency}, confidence={classification.confidence})"],
    }