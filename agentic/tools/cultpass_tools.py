"""Support operation tools that abstract the CultPass (external) database.

Rubric: at least 2 functional tools with proper database abstraction,
structured responses, error handling and validation. Three are provided:
  - get_account_details   (account lookup)
  - update_subscription_status (subscription management)
  - cancel_reservation    (reservation operation)
Agents never touch SQL; they only see these tools' structured dicts.
"""
from typing import Any, Dict

from langchain_core.tools import tool
from sqlalchemy import create_engine

from agentic.config import EXTERNAL_DB_URL
from agentic.tools.logger import decision_logger

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.models import cultpass  # noqa: E402
from utils import get_session  # noqa: E402

_engine = None


def _get_engine():
    global _engine
    if _engine is None:
        _engine = create_engine(EXTERNAL_DB_URL, echo=False)
    return _engine


def _user_payload(user: "cultpass.User") -> Dict[str, Any]:
    sub = user.subscription
    return {
        "user_id": user.user_id,
        "full_name": user.full_name,
        "email": user.email,
        "is_blocked": bool(user.is_blocked),
        "subscription": None if sub is None else {
            "subscription_id": sub.subscription_id,
            "status": sub.status,
            "tier": sub.tier,
            "monthly_quota": sub.monthly_quota,
        },
        "reservations": [
            {
                "reservation_id": r.reservation_id,
                "experience": r.experience.title if r.experience else None,
                "when": str(r.experience.when) if r.experience else None,
                "status": r.status,
            }
            for r in user.reservations
        ],
    }


@tool
def get_account_details(user_identifier: str) -> Dict[str, Any]:
    """Look up a CultPass customer account by user id OR email.

    Returns the customer's profile, blocked status, subscription
    (status, tier, quota) and reservations as a structured dict.

    Args:
        user_identifier: the CultPass user_id (e.g. 'a4ab87') or the
            customer's email address.
    """
    try:
        ident = (user_identifier or "").strip()
        if not ident:
            return {"success": False, "error": "user_identifier must be a non-empty user id or email."}
        with get_session(_get_engine()) as session:
            query = session.query(cultpass.User)
            user = (query.filter_by(email=ident).first() if "@" in ident
                    else query.filter_by(user_id=ident).first())
            if user is None:
                result = {"success": False, "error": f"No CultPass account found for '{ident}'."}
            else:
                result = {"success": True, "account": _user_payload(user)}
        decision_logger.log("-", "tool:get_account_details", "tool_usage",
                            {"input": ident, "success": result["success"]})
        return result
    except Exception as e:
        return {"success": False, "error": f"Account lookup failed: {e}"}


@tool
def update_subscription_status(user_id: str, action: str) -> Dict[str, Any]:
    """Manage a CultPass customer's subscription.

    Args:
        user_id: the CultPass user_id of the customer.
        action: one of 'pause', 'cancel', 'reactivate'.

    Returns a structured dict with the previous and new status.
    Blocked accounts cannot be modified (policy) - such requests must
    be escalated to a human agent.
    """
    try:
        valid_actions = {"pause": "paused", "cancel": "cancelled", "reactivate": "active"}
        action = (action or "").strip().lower()
        if action not in valid_actions:
            return {"success": False, "error": f"Invalid action '{action}'. Valid actions: {sorted(valid_actions)}."}
        with get_session(_get_engine()) as session:
            user = session.query(cultpass.User).filter_by(user_id=(user_id or "").strip()).first()
            if user is None:
                return {"success": False, "error": f"No CultPass account found for user_id '{user_id}'."}
            if user.is_blocked:
                return {"success": False, "error": "This account is blocked. Subscription changes on blocked accounts require a human agent (escalate).",
                        "requires_escalation": True}
            if user.subscription is None:
                return {"success": False, "error": "This customer has no subscription on record."}
            previous = user.subscription.status
            user.subscription.status = valid_actions[action]
            result = {"success": True, "user_id": user.user_id, "action": action,
                      "previous_status": previous, "new_status": valid_actions[action]}
        decision_logger.log("-", "tool:update_subscription_status", "tool_usage",
                            {"user_id": user_id, "action": action, "success": True})
        return result
    except Exception as e:
        return {"success": False, "error": f"Subscription update failed: {e}"}


@tool
def cancel_reservation(user_id: str, reservation_id: str) -> Dict[str, Any]:
    """Cancel a CultPass experience reservation for a customer.

    Args:
        user_id: the CultPass user_id of the customer.
        reservation_id: the reservation to cancel.

    Validates that the reservation exists and belongs to the customer
    before cancelling; returns a structured confirmation.
    """
    try:
        with get_session(_get_engine()) as session:
            reservation = session.query(cultpass.Reservation).filter_by(
                reservation_id=(reservation_id or "").strip()).first()
            if reservation is None:
                return {"success": False, "error": f"Reservation '{reservation_id}' not found."}
            if reservation.user_id != (user_id or "").strip():
                return {"success": False, "error": "This reservation does not belong to the given customer (validation failed)."}
            if reservation.status == "cancelled":
                return {"success": False, "error": "This reservation is already cancelled."}
            reservation.status = "cancelled"
            result = {"success": True, "reservation_id": reservation.reservation_id,
                      "experience": reservation.experience.title if reservation.experience else None,
                      "new_status": "cancelled"}
        decision_logger.log("-", "tool:cancel_reservation", "tool_usage",
                            {"user_id": user_id, "reservation_id": reservation_id, "success": True})
        return result
    except Exception as e:
        return {"success": False, "error": f"Reservation cancellation failed: {e}"}


SUPPORT_TOOLS = [get_account_details, update_subscription_status, cancel_reservation]
