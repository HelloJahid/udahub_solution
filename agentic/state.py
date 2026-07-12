"""Shared TicketState flowing through the UDA-Hub graph (design doc s4)."""
import operator
from typing import Annotated, Any, Dict, List, Optional, Literal

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class TicketClassification(BaseModel):
    """Structured output of the classifier agent."""
    issue_type: Literal["technical", "billing", "account", "reservation", "general"] = Field(
        description="Primary category of the ticket")
    intent: Literal["question", "action_request"] = Field(
        description="'question' = informational, answerable from the knowledge base; "
                    "'action_request' = requires performing an operation on the customer's account")
    urgency: Literal["low", "medium", "high"] = Field(description="How urgent the ticket is")
    complexity: Literal["low", "medium", "high"] = Field(description="How complex resolving it appears")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in this classification")
    reasoning: str = Field(description="Brief explanation of the classification")


class TicketState(dict):
    pass


from typing import TypedDict  # noqa: E402


class TicketState(TypedDict):  # noqa: F811
    # Conversation
    messages: Annotated[List[BaseMessage], add_messages]
    # Ticket identity and metadata
    account_id: str
    ticket_id: str
    user_info: Dict[str, Any]        # external_user_id, name, channel, urgency hint
    # Long-term memory context (loaded by memory_recall)
    long_term_context: str
    # Classification
    classification: Optional[TicketClassification]
    # Knowledge retrieval
    retrieved_articles: List[Dict[str, Any]]
    knowledge_confidence: float
    # Outcome
    resolution_status: str            # in_progress | resolved | escalated
    next_agent: str
    # Audit trails (append-only)
    tools_used: Annotated[List[str], operator.add]
    decisions: Annotated[List[str], operator.add]
