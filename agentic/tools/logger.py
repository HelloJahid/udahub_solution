"""Structured, searchable decision logging for UDA-Hub.

Every agent decision, routing choice, tool invocation and outcome is
appended as a JSON line to data/core/logs/decisions_<date>.jsonl and
kept in memory. search_logs() makes the log queryable, satisfying the
'all logs are structured and searchable' requirement.
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from agentic.config import LOGS_DIR


class DecisionLogger:
    def __init__(self, logs_dir: Path = LOGS_DIR):
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.logs_dir / f"decisions_{datetime.now().strftime('%Y%m%d')}.jsonl"
        self._entries: List[Dict[str, Any]] = []

    def log(self, ticket_id: str, agent: str, event_type: str, detail: Dict[str, Any]) -> Dict[str, Any]:
        """event_type: one of classification | routing | retrieval |
        tool_usage | resolution | escalation | memory | error"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "ticket_id": ticket_id,
            "agent": agent,
            "event_type": event_type,
            "detail": detail,
        }
        self._entries.append(entry)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        return entry

    def search_logs(self, ticket_id: Optional[str] = None, agent: Optional[str] = None,
                    event_type: Optional[str] = None, text: Optional[str] = None) -> List[Dict[str, Any]]:
        """Search structured logs by any combination of filters (this
        session plus everything on disk)."""
        entries = []
        for path in sorted(self.logs_dir.glob("decisions_*.jsonl")):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        entries.append(json.loads(line))
        results = []
        for e in entries:
            if ticket_id and e.get("ticket_id") != ticket_id:
                continue
            if agent and e.get("agent") != agent:
                continue
            if event_type and e.get("event_type") != event_type:
                continue
            if text and text.lower() not in json.dumps(e).lower():
                continue
            results.append(e)
        return results


# Shared logger instance used across all agents and tools
decision_logger = DecisionLogger()
