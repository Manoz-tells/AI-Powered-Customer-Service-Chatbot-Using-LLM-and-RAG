from datetime import datetime, time, timedelta, date
import re
from typing import Dict, Any, Optional, Set

from pii_masker import PIIMasker


def _contains_term(text: str, term: str) -> bool:
    """Match escalation phrases using word boundaries to prevent substring false positives."""
    return bool(re.search(r"\b" + re.escape(term) + r"\b", text))


class EscalationEngine:

    def __init__(
        self,
        business_start: time = time(9, 0),
        business_end: time = time(18, 0),
        unresolved_limit_minutes: int = 15,
        weekends: Optional[Set[int]] = None,
        holidays: Optional[Set[date]] = None,
        repeated_negative_limit: int = 3
    ):
        self.business_start = business_start
        self.business_end = business_end
        self.unresolved_limit_minutes = unresolved_limit_minutes
        self.weekends = set(weekends) if weekends is not None else {5, 6}
        self.holidays = set(holidays) if holidays is not None else set()
        self.repeated_negative_limit = repeated_negative_limit
        self.pii_masker = PIIMasker()

    def _is_business_hours(self, dt: datetime) -> bool:
        if dt.weekday() in self.weekends:
            return False
        if dt.date() in self.holidays:
            return False
        return self.business_start <= dt.time() < self.business_end

    def _next_working_day_start(self, dt: datetime) -> datetime:
        candidate_date = dt.date()
        if dt.time() >= self.business_start:
            candidate_date += timedelta(days=1)

        while candidate_date.weekday() in self.weekends or candidate_date in self.holidays:
            candidate_date += timedelta(days=1)

        return datetime.combine(candidate_date, self.business_start)

    def _count_negative_turns(self, messages: list, current_sentiment: str) -> int:
        negative_cues = [
            "problem", "issue", "wrong", "failed", "failure", "not working",
            "cancel", "complaint", "disappointed", "frustrated", "angry",
            "annoyed", "useless", "terrible", "worst", "charged twice",
            "hacked", "compromised", "urgent", "broken", "refund",
            "dikkat", "galat", "pareshan", "problema", "problème", "fehler"
        ]
        count = 0
        for idx, msg in enumerate(messages):
            lower = str(msg).lower()
            is_last = idx == len(messages) - 1
            if is_last and current_sentiment in {"negative", "frustrated", "urgent", "sarcastic"}:
                count += 1
            elif any(_contains_term(lower, cue) for cue in negative_cues):
                count += 1
        return count

    def evaluate(
        self,
        message: str,
        sentiment: str,
        confidence: float,
        conversation_start: datetime,
        current_time: datetime = None,
        conversation_history: list = None
    ) -> Dict[str, Any]:

        if current_time is None:
            current_time = datetime.now()

        if conversation_history is None:
            conversation_history = []

        recent_history = conversation_history[-10:]
        all_messages = list(recent_history) + [message]

        full_conversation = " ".join(all_messages).lower()

        reasons = []
        conditions = []

        # ====================================================
        # ACCOUNT COMPROMISE (Calm or Emotional, Multilingual)
        # ====================================================

        account_compromise_terms = [
            "account hacked",
            "account compromised",
            "account breached",
            "someone accessed my account",
            "someone has accessed my account",
            "someone got into my account",
            "someone logged into my account",
            "someone has logged into my account",
            "unauthorized access",
            "unauthorized login",
            "unauthorized activity on my account",
            "unauthorized transaction",
            "account takeover",
            "cuenta hackeada",
            "acceso no autorizado",
            "compte piraté",
            "accès non autorisé",
            "account hack",
        ]

        if any(
            _contains_term(full_conversation, term)
            for term in account_compromise_terms
        ):
            reasons.append("Possible account compromise")
            conditions.append("account_compromise")

        # ====================================================
        # DUPLICATE PAYMENT
        # ====================================================

        duplicate_payment_terms = [
            "charged twice",
            "charged two times",
            "billed twice",
            "double charged",
            "debited twice",
            "duplicate payment",
            "duplicate charge",
            "charged twice for",
            "cobrado dos veces",
            "pago duplicado",
            "facturé deux fois",
            "paiement en double",
            "do baar paise",
        ]

        if any(
            _contains_term(full_conversation, term)
            for term in duplicate_payment_terms
        ):
            reasons.append("Possible duplicate payment")
            conditions.append("duplicate_payment")

        # ====================================================
        # LEGAL THREAT
        # ====================================================

        legal_terms = [
            "sue",
            "lawsuit",
            "legal action",
            "lawyer",
            "attorney",
            "solicitor",
            "consumer court",
            "take this to court",
            "regulatory complaint",
            "demanda",
            "abogado",
            "avocat",
            "poursuite",
        ]

        if any(
            _contains_term(full_conversation, term)
            for term in legal_terms
        ):
            reasons.append(
                "Legal threat or legal escalation"
            )
            conditions.append("legal_threat")

        # ====================================================
        # REPEATED NEGATIVE MESSAGES
        # ====================================================

        negative_turn_count = self._count_negative_turns(all_messages, sentiment)
        if negative_turn_count >= self.repeated_negative_limit:
            reasons.append(
                f"Repeated negative messages detected ({negative_turn_count} turns)"
            )
            conditions.append("repeated_negative")

        # ====================================================
        # BUSINESS HOURS (Weekends & Holidays Aware)
        # ====================================================

        business_hours = self._is_business_hours(current_time)

        high_risk = any(
            c in {"account_compromise", "duplicate_payment", "legal_threat"}
            for c in conditions
        )

        # ====================================================
        # AFTER-HOURS URGENT / HIGH-RISK
        # ====================================================

        after_hours_urgent = (
            (sentiment == "urgent" or high_risk)
            and not business_hours
        )

        if sentiment == "urgent" and not business_hours:
            reasons.append(
                "Urgent complaint received after business hours"
            )
            conditions.append("after_hours_urgent")
        elif high_risk and not business_hours:
            reasons.append(
                "High-risk complaint received after business hours"
            )

        # ====================================================
        # WAITING TIME
        # ====================================================

        waiting_minutes = (
            current_time - conversation_start
        ).total_seconds() / 60

        # ====================================================
        # NEGATIVE TIMEOUT (> 15 minutes)
        # ====================================================

        unresolved_negative = (
            sentiment in {
                "negative",
                "frustrated",
                "urgent",
                "sarcastic"
            }
            and waiting_minutes > self.unresolved_limit_minutes
        )

        if unresolved_negative:
            reasons.append(
                "Negative conversation unresolved for more than "
                f"{self.unresolved_limit_minutes} minutes"
            )
            conditions.append("negative_timeout")

        # ====================================================
        # ESCALATION & QUEUE ROUTING DECISION
        # ====================================================

        should_escalate = len(conditions) > 0
        scheduled_for = None

        if after_hours_urgent:
            queue = "on-call"
        elif should_escalate:
            queue = "priority-escalation"
        elif not business_hours and sentiment in {"negative", "frustrated", "sarcastic"}:
            queue = "next-working-day"
            scheduled_for = self._next_working_day_start(current_time).isoformat()
            reasons.append("Normal complaint received outside business hours; scheduled for next working day")
        else:
            queue = "normal"

        return {
            "escalate": should_escalate,
            "queue": queue,
            "scheduled_for": scheduled_for,
            "business_hours": business_hours,
            "negative_turn_count": negative_turn_count,
            "conditions": conditions,
            "reasons": reasons,
            "waiting_minutes": round(
                waiting_minutes,
                2
            ),
            "escalated_at": (
                current_time.isoformat()
                if should_escalate
                else None
            )
        }

    def create_escalation_record(
        self,
        escalation_result: Dict[str, Any],
        conversation_history: list,
        current_message: str
    ) -> Dict[str, Any]:

        if not escalation_result["escalate"]:
            return {
                "escalated": False,
                "record": None
            }

        conversation = (
            conversation_history[-10:]
            + [current_message]
        )

        raw_summary = " ".join(conversation)
        masked_summary = self.pii_masker.mask(raw_summary)

        record = {
            "reason": escalation_result["reasons"],
            "activated_conditions": (
                escalation_result["conditions"]
            ),
            "conversation_summary": masked_summary,
            "queue": escalation_result["queue"],
            "scheduled_for": escalation_result.get("scheduled_for"),
            "waiting_minutes": (
                escalation_result["waiting_minutes"]
            ),
            "escalated_at": (
                escalation_result["escalated_at"]
            )
        }

        return {
            "escalated": True,
            "record": record
        }


if __name__ == "__main__":

    engine = EscalationEngine()

    start_time = datetime(2026, 9, 10, 10, 0)
    now_time = datetime(2026, 9, 10, 10, 20)

    res = engine.evaluate(
        message="Someone logged into my account and I was charged twice.",
        sentiment="frustrated",
        confidence=0.90,
        conversation_start=start_time,
        current_time=now_time
    )

    print("Escalation Evaluation:")
    print(res)
    print("\nEscalation Record:")
    print(engine.create_escalation_record(res, [], "Someone logged into my account and I was charged twice."))
