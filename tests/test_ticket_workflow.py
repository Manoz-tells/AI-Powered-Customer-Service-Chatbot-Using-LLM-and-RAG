from datetime import datetime

from sla_manager import SLAManager
from ticket_duplicate_detector import TicketDuplicateDetector
from ticket_extractor import TicketExtractor
from ticket_handoff import TicketHandoff
from ticket_priority import TicketPriorityCalculator
from ticket_router import TicketRouter
from ticket_validator import TicketValidator
from ticket_workflow import TicketWorkflow


def test_ticket_validator_missing_and_complete():
    validator = TicketValidator()

    incomplete = validator.validate(
        {"customer": "John", "issue": None, "contact_details": ""}
    )
    assert incomplete["complete"] is False
    assert incomplete["missing_fields"] == ["issue", "contact_details"]
    assert "description of the issue and your contact details" in incomplete["clarification_message"]

    complete = validator.validate(
        {
            "customer": "John",
            "issue": "Charged twice",
            "contact_details": "john@example.com",
        }
    )
    assert complete["complete"] is True
    assert complete["missing_fields"] == []


def test_ticket_priority_sla_and_routing():
    sla = SLAManager(sla_minutes=60, business_start_hour=9, business_end_hour=18)
    # Friday 17:30 to Monday 09:30 -> 30 mins Fri + 30 mins Mon = 60 working mins -> breached
    sla_res = sla.check_sla(
        start_time=datetime(2026, 9, 11, 17, 30),
        current_time=datetime(2026, 9, 14, 9, 30),
    )
    assert sla_res["elapsed_working_minutes"] == 60
    assert sla_res["breached"] is True
    assert sla_res["status"] == "breached"

    calc = TicketPriorityCalculator()
    prio = calc.calculate(
        severity="high",
        sentiment="frustrated",
        waiting_minutes=20,
        customer_impact="high",
        sla_breached=True,
    )
    assert prio["priority"] == "critical"
    assert prio["score"] >= 12

    router = TicketRouter()
    agents = [
        {"name": "Agent A", "skills": ["payment"], "available": True, "workload": 5},
        {"name": "Agent B", "skills": ["payment"], "available": True, "workload": 1},
        {"name": "Agent C", "skills": ["payment"], "available": False, "workload": 0},
    ]
    routed = router.route_ticket("payment", agents, current_hour=11)
    assert routed["assigned"] is True
    assert routed["agent"] == "Agent B"

    after_hours = router.route_ticket("payment", agents, current_hour=22)
    assert after_hours["assigned"] is False
    assert after_hours["queue"] == "after_hours"


def test_ticket_duplicate_detector_and_handoff_masking():
    detector = TicketDuplicateDetector()
    existing = [
        {
            "ticket_id": "TICKET-001",
            "customer": "John",
            "order": "ORD-12345",
            "product": "Premium Laptop",
            "issue": "Customer was charged twice",
        }
    ]
    dup = detector.find_duplicates(
        {
            "customer": "John",
            "order": "ORD-12345",
            "product": "Premium Laptop",
            "issue": "Customer was charged twice",
        },
        existing,
    )
    assert dup["is_duplicate"] is True

    related = detector.find_related(
        {"customer": "John", "order": "ORD-12345", "product": "Other", "issue": "Need refund"},
        existing,
    )
    assert related["is_related"] is True
    assert related["related_tickets"][0]["same_order"] is True

    handoff = TicketHandoff()
    summary = handoff.create_summary(
        {
            "customer": "John",
            "order": "ORD-12345",
            "product": "Premium Laptop",
            "issue": "Call me at +91 98765 43210",
            "evidence": "Invoice attached",
            "contact_details": "john@example.com",
            "priority": "high",
            "status": "open",
        }
    )
    assert summary["contact_details"] == "j**n@example.com"
    assert "98765" not in summary["issue"]
    assert summary["issue"].endswith("3210")


def test_ticket_extractor_and_workflow_without_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    extractor = TicketExtractor()
    assert extractor.llm is None

    message = (
        "Hi, my name is John. "
        "My order ORD-12345 for the Premium Laptop was charged twice. "
        "I have an invoice showing both identical charges. "
        "You can contact me at john@example.com."
    )
    extracted = extractor.extract(message)
    assert extracted["customer"] == "John"
    assert extracted["order"] == "ORD-12345"
    assert extracted["contact_details"] == "john@example.com"
    assert extracted["evidence"] is not None

    workflow = TicketWorkflow()
    agents = [
        {"name": "Agent A", "skills": ["payment"], "available": True, "workload": 5},
        {"name": "Agent B", "skills": ["payment"], "available": True, "workload": 2},
    ]

    created = workflow.process(
        message=message,
        existing_tickets=[],
        start_time=datetime(2026, 9, 15, 10, 0),
        current_time=datetime(2026, 9, 15, 10, 20),
        severity="high",
        sentiment="frustrated",
        customer_impact="high",
        issue_type="payment",
        agents=agents,
    )
    assert created["status"] == "ticket_created"
    assert created["routing"]["agent"] == "Agent B"
    assert created["handoff"]["contact_details"] == "j**n@example.com"

    incomplete = workflow.process(
        message="My payment failed.",
        existing_tickets=[],
        start_time=datetime(2026, 9, 15, 10, 0),
        current_time=datetime(2026, 9, 15, 10, 5),
    )
    assert incomplete["status"] == "needs_information"


def test_sla_runtime_update_auto_escalation_and_group_separation():
    sla = SLAManager(sla_minutes=60)
    sla.update_config(sla_minutes=30, holidays=["2026-12-25"])
    # 2026-12-25 is a holiday -> 0 working minutes
    holiday_res = sla.check_sla(
        start_time=datetime(2026, 12, 25, 10, 0),
        current_time=datetime(2026, 12, 25, 11, 0),
    )
    assert holiday_res["elapsed_working_minutes"] == 0

    # Partial seconds do not overcount
    sec_res = sla.check_sla(
        start_time=datetime(2026, 12, 7, 10, 0, 30),
        current_time=datetime(2026, 12, 7, 10, 0, 45),
    )
    assert sec_res["elapsed_working_minutes"] == 0

    # Unrelated customers on same product must NOT be grouped
    detector = TicketDuplicateDetector()
    rel = detector.find_related(
        {"customer": "Alice", "order": "ORD-1111", "product": "Pro Cloud Plan", "issue": "Login issue"},
        [{"ticket_id": "T-1", "customer": "Bob", "order": "ORD-2222", "product": "Pro Cloud Plan", "issue": "Billing"}],
    )
    assert rel["is_related"] is False
    assert "T-1" in rel["unrelated_tickets"]

    # Handoff masks card/CVV/UPI while preserving partial email
    handoff = TicketHandoff()
    summary = handoff.create_summary({
        "customer": "Alice",
        "order": "ORD-1111",
        "product": "Pro Cloud Plan",
        "issue": "Card 4111-2222-3333-4444 CVV: 123 UPI alice@okaxis",
        "evidence": "pdf",
        "contact_details": "alice@example.com",
        "priority": "high",
    })
    assert "4111" not in summary["issue"]
    assert "123" not in summary["issue"]
    assert "alice@okaxis" not in summary["issue"]
    assert summary["contact_details"] == "a***e@example.com"
