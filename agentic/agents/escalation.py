"""Escalation agent: structured human hand-off (design doc s3)."""
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from agentic.state import TicketState
from agentic.tools.logger import decision_logger

ESCALATION_PROMPT = """You are the UDA-Hub escalation agent. Write the customer-facing escalation notice AND an internal hand-off summary for the human support team.

Format your reply exactly as:

CUSTOMER MESSAGE:
<2-3 warm sentences telling the customer a specialist will take over, acknowledging their issue>

--- INTERNAL HANDOFF SUMMARY ---
Customer: <name / external id>
Issue type: <classification>
Urgency / Complexity: <values>
What was attempted: <retrieval/tools attempted and why they were insufficient>
Relevant context: <long-term memory / retrieved article titles if any>
Recommended next step: <one concrete action for the human agent>

Ticket details:
- Customer: {name} (external id {external_user_id})
- Classification: {classification}
- Knowledge retrieval confidence: {confidence}
- Retrieved articles: {articles}
- Tools already used: {tools}
- Customer context: {context}
- Ticket conversation: {conversation}
"""


def escalation_agent(state: TicketState, config: RunnableConfig) -> dict:
    llm = config["configurable"]["llm"]
    c = state.get("classification")
    user_info = state.get("user_info", {})
    conversation = "\n".join(f"{getattr(m, 'type', 'msg')}: {m.content}"
                             for m in state.get("messages", []))

    summary = llm.invoke(ESCALATION_PROMPT.format(
        name=user_info.get("name", "unknown"),
        external_user_id=user_info.get("external_user_id", "unknown"),
        classification=(f"{c.issue_type}/{c.intent}, urgency={c.urgency}, "
                        f"complexity={c.complexity}, confidence={c.confidence}") if c else "(none)",
        confidence=state.get("knowledge_confidence", "n/a"),
        articles=[a["title"] for a in state.get("retrieved_articles", [])] or "(none)",
        tools=state.get("tools_used", []) or "(none)",
        context=state.get("long_term_context") or "(none)",
        conversation=conversation,
    ))

    decision_logger.log(state["ticket_id"], "escalation_agent", "escalation", {
        "issue_type": c.issue_type if c else None,
        "knowledge_confidence": state.get("knowledge_confidence"),
        "tools_used": state.get("tools_used", []),
    })
    return {
        "messages": [AIMessage(content=summary.content)],
        "resolution_status": "escalated",
        "next_agent": "memory_store",
        "decisions": ["escalation_agent: ticket escalated to human agent"],
    }
