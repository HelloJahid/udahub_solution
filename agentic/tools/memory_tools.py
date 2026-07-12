"""Long-term memory tools over the UDA-Hub core database.

Two persistence mechanisms (see design doc section 6):
- Conversation history: every user/AI message is stored as a
  TicketMessage row (persistent across sessions).
- UserMemory table (created here, same core sqlite DB): stores
  'resolution' and 'preference' records per customer, recalled at the
  start of any new ticket from the same customer.
"""
import uuid
from typing import Any, Dict, List

from sqlalchemy import Column, DateTime, String, Text, create_engine
from sqlalchemy.orm import declarative_base
from sqlalchemy.sql import func

from agentic.config import CORE_DB_URL, DEFAULT_ACCOUNT_ID
from agentic.tools.logger import decision_logger

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.models import udahub  # noqa: E402
from utils import get_session  # noqa: E402

MemoryBase = declarative_base()
_engine = None


class UserMemory(MemoryBase):
    """Long-term memory record for a customer (cross-session)."""
    __tablename__ = "user_memory"
    memory_id = Column(String, primary_key=True)
    account_id = Column(String, nullable=False)
    external_user_id = Column(String, nullable=False)
    kind = Column(String, nullable=False)  # 'resolution' | 'preference'
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=func.now())


def _get_engine():
    global _engine
    if _engine is None:
        _engine = create_engine(CORE_DB_URL, echo=False)
        MemoryBase.metadata.create_all(_engine)  # idempotent
    return _engine


def recall_user_context(external_user_id: str, account_id: str = DEFAULT_ACCOUNT_ID,
                        limit: int = 5) -> Dict[str, Any]:
    """Load long-term context for a returning customer: stored memories
    (resolutions + preferences) and their recent ticket history."""
    try:
        engine = _get_engine()
        memories: List[Dict[str, Any]] = []
        past_tickets: List[Dict[str, Any]] = []
        with get_session(engine) as session:
            rows = (session.query(UserMemory)
                    .filter_by(account_id=account_id, external_user_id=external_user_id)
                    .order_by(UserMemory.created_at.desc()).limit(limit).all())
            memories = [{"kind": r.kind, "content": r.content, "at": str(r.created_at)} for r in rows]

            user = (session.query(udahub.User)
                    .filter_by(account_id=account_id, external_user_id=external_user_id).first())
            if user:
                for t in user.tickets[-limit:]:
                    meta = t.ticket_metadata
                    past_tickets.append({
                        "ticket_id": t.ticket_id,
                        "status": meta.status if meta else None,
                        "issue_type": meta.main_issue_type if meta else None,
                        "first_message": t.messages[0].content if t.messages else None,
                    })
        decision_logger.log("-", "tool:recall_user_context", "memory",
                            {"external_user_id": external_user_id,
                             "memories_found": len(memories), "past_tickets": len(past_tickets)})
        return {"success": True, "memories": memories, "past_tickets": past_tickets}
    except Exception as e:
        return {"success": False, "error": f"Memory recall failed: {e}", "memories": [], "past_tickets": []}


def store_user_memory(external_user_id: str, kind: str, content: str,
                      account_id: str = DEFAULT_ACCOUNT_ID) -> Dict[str, Any]:
    """Persist a long-term memory record ('resolution' or 'preference')."""
    try:
        if kind not in ("resolution", "preference"):
            return {"success": False, "error": "kind must be 'resolution' or 'preference'."}
        if not (content or "").strip():
            return {"success": False, "error": "content must be non-empty."}
        with get_session(_get_engine()) as session:
            session.add(UserMemory(memory_id=str(uuid.uuid4()), account_id=account_id,
                                   external_user_id=external_user_id, kind=kind, content=content.strip()))
        decision_logger.log("-", "tool:store_user_memory", "memory",
                            {"external_user_id": external_user_id, "kind": kind})
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": f"Memory store failed: {e}"}


def persist_ticket_turn(ticket_id: str, role: str, content: str,
                        status: str = None, issue_type: str = None) -> Dict[str, Any]:
    """Persist a conversation turn to TicketMessage and optionally
    update TicketMetadata (status / main_issue_type)."""
    try:
        with get_session(_get_engine()) as session:
            session.add(udahub.TicketMessage(message_id=str(uuid.uuid4()), ticket_id=ticket_id,
                                             role=role, content=content))
            meta = session.query(udahub.TicketMetadata).filter_by(ticket_id=ticket_id).first()
            if meta:
                if status:
                    meta.status = status
                if issue_type:
                    meta.main_issue_type = issue_type
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": f"Persisting ticket turn failed: {e}"}
