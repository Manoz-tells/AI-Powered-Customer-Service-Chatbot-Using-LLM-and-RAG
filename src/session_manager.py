from datetime import datetime, timedelta
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from pii_masker import PIIMasker


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SessionManager:
    """
    Manages isolated customer chat sessions with configurable:
    - Context retention window (at least 10 messages)
    - 30-minute inactivity session expiration
    - 24-hour conversation summary restoration for returning customers
    """

    def __init__(
        self,
        store_dir: Optional[str] = None,
        max_history_messages: Optional[int] = None,
        inactivity_timeout_minutes: Optional[int] = None,
        summary_restore_hours: Optional[int] = None,
    ):
        self.store_dir = Path(store_dir) if store_dir else (PROJECT_ROOT / "sessions")
        self.store_dir.mkdir(parents=True, exist_ok=True)

        self.max_history_messages = (
            int(max_history_messages)
            if max_history_messages is not None
            else int(os.getenv("MAX_HISTORY_MESSAGES", "10"))
        )
        self.inactivity_timeout_minutes = (
            int(inactivity_timeout_minutes)
            if inactivity_timeout_minutes is not None
            else int(os.getenv("SESSION_INACTIVITY_MINUTES", "30"))
        )
        self.summary_restore_hours = (
            int(summary_restore_hours)
            if summary_restore_hours is not None
            else int(os.getenv("SESSION_SUMMARY_RESTORE_HOURS", "24"))
        )
        self.pii_masker = PIIMasker()
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def _session_file(self, session_id: str) -> Path:
        safe_id = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(session_id))
        return self.store_dir / f"{safe_id}.json"

    def _load_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        if session_id in self._sessions:
            return self._sessions[session_id]

        path = self._session_file(session_id)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._sessions[session_id] = data
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return None

    def _save_session(self, session_id: str, data: Dict[str, Any]) -> None:
        self._sessions[session_id] = data
        try:
            self._session_file(session_id).write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _build_summary(self, history: List[str]) -> str:
        if not history:
            return ""
        joined = " | ".join(str(msg).strip() for msg in history[-self.max_history_messages:] if str(msg).strip())
        return self.pii_masker.mask(joined[:600])

    def start_or_resume_session(
        self,
        session_id: str,
        current_time: Optional[datetime] = None,
        customer_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = current_time or datetime.now()
        existing = self._load_session(session_id)

        if existing is None:
            session_data = {
                "session_id": session_id,
                "customer_id": customer_id,
                "started_at": now.isoformat(),
                "last_activity": now.isoformat(),
                "ended_at": None,
                "active": True,
                "history": [],
                "restored_summary": None,
            }
            self._save_session(session_id, session_data)
            return {
                "session_id": session_id,
                "status": "new",
                "expired": False,
                "restored_summary": False,
                "summary": None,
                "history": [],
            }

        last_activity_dt = datetime.fromisoformat(existing["last_activity"])
        inactive_delta = now - last_activity_dt

        # Active session still within 30-minute inactivity window
        if existing.get("active", True) and inactive_delta <= timedelta(minutes=self.inactivity_timeout_minutes):
            existing["last_activity"] = now.isoformat()
            self._save_session(session_id, existing)
            return {
                "session_id": session_id,
                "status": "resumed_active",
                "expired": False,
                "restored_summary": False,
                "summary": existing.get("restored_summary"),
                "history": list(existing.get("history", [])),
            }

        # Session timed out (> 30 min inactivity)
        ended_at_dt = (
            datetime.fromisoformat(existing["ended_at"])
            if existing.get("ended_at")
            else last_activity_dt + timedelta(minutes=self.inactivity_timeout_minutes)
        )
        time_since_end = now - ended_at_dt
        prior_summary = existing.get("summary") or self._build_summary(existing.get("history", []))

        if time_since_end <= timedelta(hours=self.summary_restore_hours) and prior_summary:
            new_data = {
                "session_id": session_id,
                "customer_id": customer_id or existing.get("customer_id"),
                "started_at": now.isoformat(),
                "last_activity": now.isoformat(),
                "ended_at": None,
                "active": True,
                "history": [],
                "restored_summary": prior_summary,
            }
            self._save_session(session_id, new_data)
            return {
                "session_id": session_id,
                "status": "restored_within_24h",
                "expired": True,
                "restored_summary": True,
                "summary": prior_summary,
                "history": [],
            }

        # Beyond 24 hours: start completely fresh session
        fresh_data = {
            "session_id": session_id,
            "customer_id": customer_id or existing.get("customer_id"),
            "started_at": now.isoformat(),
            "last_activity": now.isoformat(),
            "ended_at": None,
            "active": True,
            "history": [],
            "restored_summary": None,
        }
        self._save_session(session_id, fresh_data)
        return {
            "session_id": session_id,
            "status": "expired_new_session",
            "expired": True,
            "restored_summary": False,
            "summary": None,
            "history": [],
        }

    def end_session(self, session_id: str, current_time: Optional[datetime] = None) -> Dict[str, Any]:
        now = current_time or datetime.now()
        existing = self._load_session(session_id)
        if existing is None:
            return {"ended": False, "reason": "SESSION_NOT_FOUND"}

        summary = self._build_summary(existing.get("history", []))
        existing["active"] = False
        existing["ended_at"] = now.isoformat()
        existing["summary"] = summary
        self._save_session(session_id, existing)
        return {"ended": True, "summary": summary, "ended_at": existing["ended_at"]}

    def record_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: Optional[str] = None,
        current_time: Optional[datetime] = None,
    ) -> List[str]:
        now = current_time or datetime.now()
        state = self.start_or_resume_session(session_id, current_time=now)
        session_data = self._load_session(session_id)

        history = list(session_data.get("history", []))
        if user_message:
            history.append(self.pii_masker.mask(str(user_message)))
        if assistant_message:
            history.append("Assistant: " + self.pii_masker.mask(str(assistant_message)))

        keep_count = max(10, self.max_history_messages)
        session_data["history"] = history[-keep_count:]
        session_data["last_activity"] = now.isoformat()
        session_data["summary"] = self._build_summary(session_data["history"])
        self._save_session(session_id, session_data)
        return list(session_data["history"])

    def get_history(self, session_id: str) -> List[str]:
        session_data = self._load_session(session_id)
        if not session_data:
            return []
        return list(session_data.get("history", []))
