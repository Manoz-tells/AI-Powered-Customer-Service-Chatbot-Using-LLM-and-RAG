from datetime import datetime
import json
from types import SimpleNamespace

from escalation_engine import EscalationEngine
from sentiment_analyzer import SentimentAnalyzer
from tone_adjuster import ToneAdjuster


def test_sentiment_analyzer_fallback_without_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    analyzer = SentimentAnalyzer()
    assert analyzer.llm is None

    urgent = analyzer.analyze("Please fix this URGENT issue right now!")
    assert urgent["sentiment"] == "urgent"
    assert urgent["fallback"] is True

    sarcastic = analyzer.analyze("Yeah right, thanks for nothing!")
    assert sarcastic["sentiment"] == "sarcastic"

    frustrated = analyzer.analyze(
        "Can you check again?",
        conversation_history=["Nobody has fixed this, I already contacted support."],
    )
    assert frustrated["sentiment"] == "frustrated"

    positive = analyzer.analyze("Thank you so much, that was helpful!")
    assert positive["sentiment"] == "positive"

    neutral = analyzer.analyze("What are your support hours?")
    assert neutral["sentiment"] == "neutral"


def test_sentiment_analyzer_with_mock_llm_and_rate_limit_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    analyzer = SentimentAnalyzer()

    class MockLLM:
        def invoke(self, prompt):
            payload = {
                "sentiment": "frustrated",
                "confidence": 0.92,
                "reason": "Repeated billing issue",
            }
            return SimpleNamespace(content=f"```json\n{json.dumps(payload)}\n```")

    analyzer.llm = MockLLM()
    res = analyzer.analyze("Still broken")
    assert res["sentiment"] == "frustrated"
    assert res["confidence"] == 0.92
    assert res["fallback"] is False

    class QuotaLLM:
        def invoke(self, prompt):
            raise RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded")

    analyzer.llm = QuotaLLM()
    fallback_res = analyzer.analyze("This is an urgent problem!")
    assert fallback_res["sentiment"] == "urgent"
    assert fallback_res["fallback"] is True


def test_tone_adjuster_without_key_and_with_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    adjuster = ToneAdjuster()
    assert adjuster.llm is None

    original = "Duplicate payments are reviewed within 5 business days."
    assert adjuster.adjust(original, "frustrated", 0.9) == original

    class QuotaLLM:
        def invoke(self, prompt):
            raise RuntimeError("503 Service Unavailable")

    adjuster.llm = QuotaLLM()
    assert adjuster.adjust(original, "urgent", 0.95) == original


def test_escalation_engine_word_boundary_prevents_issue_sue_false_positive():
    engine = EscalationEngine()
    start = datetime(2026, 9, 10, 10, 0)
    current = datetime(2026, 9, 10, 10, 5)

    # Regression: "issue" contains substring "sue" and must NOT trigger legal_threat.
    no_legal = engine.evaluate(
        message="I have an issue with my wireless mouse.",
        sentiment="negative",
        confidence=0.85,
        conversation_start=start,
        current_time=current,
    )
    assert "legal_threat" not in no_legal["conditions"]
    assert no_legal["escalate"] is False
    assert no_legal["queue"] == "normal"

    # Explicit legal threat MUST still trigger.
    legal = engine.evaluate(
        message="If this isn't fixed today I will sue and contact my lawyer.",
        sentiment="frustrated",
        confidence=0.95,
        conversation_start=start,
        current_time=current,
    )
    assert "legal_threat" in legal["conditions"]
    assert legal["escalate"] is True
    assert legal["queue"] == "priority-escalation"


def test_escalation_engine_conditions_and_record():
    engine = EscalationEngine()
    start = datetime(2026, 9, 10, 20, 0)
    current = datetime(2026, 9, 10, 20, 25)

    res = engine.evaluate(
        message="Someone logged into my account and I was charged twice!",
        sentiment="urgent",
        confidence=0.98,
        conversation_start=start,
        current_time=current,
    )
    assert res["escalate"] is True
    assert res["queue"] == "on-call"
    assert set(res["conditions"]) == {
        "account_compromise",
        "duplicate_payment",
        "after_hours_urgent",
        "negative_timeout",
    }

    record = engine.create_escalation_record(res, ["Previous message"], "Current")
    assert record["escalated"] is True
    assert record["record"]["queue"] == "on-call"
    assert "Previous message Current" == record["record"]["conversation_summary"]


def test_repeated_negative_weekend_and_next_working_day_escalation():
    from datetime import date
    engine = EscalationEngine(holidays={date(2026, 12, 25)}, repeated_negative_limit=3)

    # 1. Repeated negative messages trigger escalation during business hours
    rep = engine.evaluate(
        message="This is still not working.",
        sentiment="negative",
        confidence=0.85,
        conversation_start=datetime(2026, 12, 7, 10, 0),
        current_time=datetime(2026, 12, 7, 10, 5),
        conversation_history=["I have a problem with billing.", "Still wrong amount!"],
    )
    assert rep["escalate"] is True
    assert "repeated_negative" in rep["conditions"]

    # 2. Normal complaint outside business hours -> scheduled for next working day
    after_hours_normal = engine.evaluate(
        message="My invoice has a minor issue.",
        sentiment="negative",
        confidence=0.80,
        conversation_start=datetime(2026, 12, 11, 20, 0),  # Friday 20:00
        current_time=datetime(2026, 12, 11, 20, 5),
    )
    assert after_hours_normal["escalate"] is False
    assert after_hours_normal["queue"] == "next-working-day"
    assert after_hours_normal["scheduled_for"].startswith("2026-12-14T09:00:00")

    # 3. Weekend urgent complaint -> on-call queue
    weekend_urgent = engine.evaluate(
        message="Urgent problem on Saturday!",
        sentiment="urgent",
        confidence=0.90,
        conversation_start=datetime(2026, 12, 12, 11, 0),  # Saturday 11:00
        current_time=datetime(2026, 12, 12, 11, 5),
    )
    assert weekend_urgent["escalate"] is True
    assert weekend_urgent["queue"] == "on-call"
