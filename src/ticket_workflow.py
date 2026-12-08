from datetime import datetime
from typing import Dict, Any, List, Optional

from ticket_extractor import TicketExtractor
from ticket_validator import TicketValidator
from ticket_priority import TicketPriorityCalculator
from ticket_duplicate_detector import TicketDuplicateDetector
from sla_manager import SLAManager
from ticket_router import TicketRouter
from ticket_handoff import TicketHandoff


class TicketWorkflow:

    def __init__(
        self,
        sla_manager: Optional[SLAManager] = None,
        router: Optional[TicketRouter] = None,
        holidays: Optional[List[str]] = None,
        priority_sla_minutes: Optional[Dict[str, int]] = None
    ):

        self.extractor = TicketExtractor()
        self.validator = TicketValidator()
        self.priority_calculator = TicketPriorityCalculator()
        self.duplicate_detector = TicketDuplicateDetector()
        self.sla_manager = sla_manager or SLAManager(
            holidays=holidays,
            priority_sla_minutes=priority_sla_minutes
        )
        self.router = router or TicketRouter(holidays=holidays)
        self.handoff = TicketHandoff()

    def process(
        self,
        message: str,
        existing_tickets: List[Dict[str, Any]],
        start_time: datetime,
        current_time: datetime,
        conversation_history: List[str] = None,
        severity: str = "medium",
        sentiment: str = "neutral",
        customer_impact: str = "medium",
        issue_type: str = "general",
        agents: List[Dict[str, Any]] = None,
        uploaded_evidence: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:

        # 1. Extract ticket information
        ticket = self.extractor.extract(
            message=message,
            conversation_history=conversation_history
        )

        # Enrich missing fields from verified uploaded evidence (never invent values)
        if isinstance(uploaded_evidence, dict):
            ev = uploaded_evidence.get("evidence", uploaded_evidence)
            if isinstance(ev, dict):
                if not ticket.get("order") and ev.get("order_ids"):
                    ticket["order"] = ev["order_ids"][0]
                if not ticket.get("product") and ev.get("product_names"):
                    ticket["product"] = ev["product_names"][0]
                if not ticket.get("evidence"):
                    parts = []
                    if ev.get("order_ids"):
                        parts.append("Order " + str(ev["order_ids"][0]))
                    if ev.get("amounts"):
                        parts.append("Amount " + str(ev["amounts"][0]))
                    if ev.get("error_codes"):
                        parts.append("Error " + str(ev["error_codes"][0]))
                    if parts:
                        ticket["evidence"] = "Uploaded file (" + ", ".join(parts) + ")"

        # 2. Validate mandatory information
        validation = self.validator.validate(ticket)

        if not validation["complete"]:
            return {
                "status": "needs_information",
                "ticket": ticket,
                "validation": validation
            }

        # 3. Calculate SLA & priority
        preliminary_priority = severity.lower() if severity else "medium"
        sla_result = self.sla_manager.check_sla(
            start_time=start_time,
            current_time=current_time,
            priority=preliminary_priority
        )

        priority_result = self.priority_calculator.calculate(
            severity=severity,
            sentiment=sentiment,
            waiting_minutes=sla_result["elapsed_working_minutes"],
            customer_impact=customer_impact,
            sla_breached=sla_result["breached"],
            sla_warning=sla_result["warning"]
        )

        ticket["priority"] = priority_result["priority"]

        # 4. Check for duplicate tickets
        duplicate_result = self.duplicate_detector.find_duplicates(
            new_ticket=ticket,
            existing_tickets=existing_tickets
        )

        # 5. Check for related tickets & grouping
        related_result = self.duplicate_detector.find_related(
            new_ticket=ticket,
            existing_tickets=existing_tickets
        )
        if related_result.get("group_id"):
            ticket["group_id"] = related_result["group_id"]

        # 6. Route ticket
        if agents is None:
            agents = []

        routing_result = self.router.route_ticket(
            issue_type=issue_type,
            agents=agents,
            current_hour=current_time.hour,
            current_time=current_time,
            priority=ticket["priority"]
        )

        # 7. Determine final status & SLA auto-escalation
        ticket["status"] = "open"
        ticket["sla_escalated"] = False
        ticket["escalation_queue"] = None

        if duplicate_result["is_duplicate"]:
            ticket["status"] = "duplicate"
        elif sla_result["breached"]:
            ticket["status"] = "sla_breached"
            ticket["sla_escalated"] = True
            ticket["escalation_queue"] = "sla-breach-escalation"
        elif not routing_result["assigned"]:
            ticket["status"] = "awaiting_assignment"

        handoff_summary = self.handoff.create_summary(
            ticket
        )

        return {
            "status": "ticket_created",
            "ticket": ticket,
            "validation": validation,
            "priority": priority_result,
            "sla": sla_result,
            "duplicate": duplicate_result,
            "related": related_result,
            "routing": routing_result,
            "handoff": handoff_summary
        }


if __name__ == "__main__":

    workflow = TicketWorkflow()

    existing_tickets = [
        {
            "ticket_id": "TICKET-001",
            "customer": "Sarah",
            "order": "ORD-67890",
            "product": "Wireless Mouse",
            "issue": "Mouse is not working"
        }
    ]

    agents = [
        {
            "name": "Agent A",
            "skills": ["payment", "refund"],
            "available": True,
            "workload": 5
        },
        {
            "name": "Agent B",
            "skills": ["payment", "technical"],
            "available": True,
            "workload": 2
        }
    ]

    message = """
    Hi, my name is John.
    My order ORD-12345 for the Premium Laptop was charged twice.
    I have an invoice showing both identical charges.
    You can contact me at john@example.com.
    """

    start_time = datetime(2026, 9, 15, 10, 0)
    current_time = datetime(2026, 9, 15, 10, 20)

    result = workflow.process(
        message=message,
        existing_tickets=existing_tickets,
        start_time=start_time,
        current_time=current_time,
        severity="high",
        sentiment="frustrated",
        customer_impact="high",
        issue_type="payment",
        agents=agents
    )

    print(result)
