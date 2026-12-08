from datetime import datetime, timedelta

from language_manager import LanguageManager
from session_manager import SessionManager


def test_multilingual_detection_mixed_language_and_clarification():
    manager = LanguageManager()

    # Mixed Hinglish + English keeps dominant Hindi and detects mixed-language
    hinglish = manager.process_message("Mera order ORD-2048 abhi tak nahi aaya hai please help")
    assert hinglish["language"] == "hi"
    assert hinglish["mixed_language"] is True
    assert "ORD-2048" in hinglish["identifiers"]

    # Spanish & French & German support
    es = manager.process_message("Hola necesito ayuda con mi pedido ORD-9001 por favor")
    assert es["language"] == "es"
    assert "ORD-9001" in es["identifiers"]

    fr = manager.process_message("Bonjour merci j'ai besoin d'aide pour ma commande ORD-7788")
    assert fr["language"] == "fr"

    de = manager.process_message("Hallo ich brauche hilfe mit meiner bestellung ORD-5544")
    assert de["language"] == "de"

    # Low confidence / gibberish triggers clarification
    unclear = manager.process_message("xzq prt")
    assert unclear["needs_clarification"] is True
    assert unclear["clarification_message"] is not None

    # Typo normalization preserves IDs while fixing spelling
    typo = manager.process_message("Need refnd for ORD-3311 paymnt")
    assert "refund" in typo["normalized_message"]
    assert "ORD-3311" in typo["identifiers"]

    # Multi-request and correction detection
    multi = manager.process_message("Track my order ORD-1010 and also check my refund; actually it is ORD-2020")
    assert len(multi["requests"]) >= 2
    assert multi["correction"] is not None


def test_session_isolation_inactivity_expiry_and_24h_restore(tmp_path):
    mgr = SessionManager(
        store_dir=str(tmp_path / "sessions"),
        max_history_messages=10,
        inactivity_timeout_minutes=30,
        summary_restore_hours=24,
    )

    t0 = datetime(2026, 12, 7, 10, 0)
    # Concurrent isolated sessions
    for i in range(1, 13):
        mgr.record_turn("cust_A", f"Turn {i} from A", current_time=t0 + timedelta(minutes=1))
    mgr.record_turn("cust_B", "Separate message from B", current_time=t0 + timedelta(minutes=1))

    hist_a = mgr.get_history("cust_A")
    hist_b = mgr.get_history("cust_B")
    assert len(hist_a) == 10
    assert hist_b == ["Separate message from B"]

    # Within 30 min -> active resume
    active = mgr.start_or_resume_session("cust_A", current_time=t0 + timedelta(minutes=20))
    assert active["status"] == "resumed_active"
    assert active["expired"] is False

    # > 30 min inactivity, <= 24 hours -> expired, restores summary
    within_24h = mgr.start_or_resume_session("cust_A", current_time=t0 + timedelta(hours=3))
    assert within_24h["expired"] is True
    assert within_24h["restored_summary"] is True
    assert "Turn 12 from A" in within_24h["summary"]

    # > 24 hours after inactivity -> fresh session, no restored summary
    after_24h = mgr.start_or_resume_session("cust_B", current_time=t0 + timedelta(hours=30))
    assert after_24h["expired"] is True
    assert after_24h["restored_summary"] is False
    assert after_24h["summary"] is None
