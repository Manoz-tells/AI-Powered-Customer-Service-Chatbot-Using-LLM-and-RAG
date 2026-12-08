from typing import Dict, Any, List
from difflib import SequenceMatcher
import re


class TicketDuplicateDetector:

    def __init__(self, similarity_threshold: float = 0.70):
        self.similarity_threshold = similarity_threshold

    def _normalize(self, text: str) -> str:
        return " ".join(
            str(text).lower().strip().split()
        )

    def _tokens(self, text: str) -> set:
        return set(re.findall(r"[a-z0-9]+", self._normalize(text)))

    def _similarity(
        self,
        first_text: str,
        second_text: str
    ) -> float:

        first = self._normalize(first_text)
        second = self._normalize(second_text)
        if not first or not second:
            return 0.0

        seq_ratio = SequenceMatcher(None, first, second).ratio()
        t1 = self._tokens(first)
        t2 = self._tokens(second)
        jaccard = (len(t1 & t2) / len(t1 | t2)) if (t1 and t2) else 0.0
        return max(seq_ratio, jaccard)

    def _ticket_text(self, ticket: Dict[str, Any]) -> str:

        fields = [
            ticket.get("customer"),
            ticket.get("order"),
            ticket.get("product"),
            ticket.get("issue")
        ]

        return " ".join(
            str(value)
            for value in fields
            if value
        )

    def find_duplicates(
        self,
        new_ticket: Dict[str, Any],
        existing_tickets: List[Dict[str, Any]]
    ) -> Dict[str, Any]:

        new_text = self._ticket_text(new_ticket)
        new_order = new_ticket.get("order")
        new_customer = self._normalize(new_ticket.get("customer") or "")
        new_issue = self._normalize(new_ticket.get("issue") or "")

        matches = []

        for ticket in existing_tickets:

            existing_text = self._ticket_text(ticket)
            similarity = self._similarity(new_text, existing_text)

            same_order = bool(new_order and new_order == ticket.get("order"))
            same_customer = bool(
                new_customer
                and new_customer == self._normalize(ticket.get("customer") or "")
            )
            issue_sim = self._similarity(
                new_issue,
                ticket.get("issue") or ""
            )

            is_match = (
                similarity >= self.similarity_threshold
                or (same_order and same_customer and issue_sim >= 0.45)
            )

            if is_match:
                matches.append({
                    "ticket_id": ticket.get("ticket_id"),
                    "similarity": round(max(similarity, issue_sim), 2)
                })

        return {
            "is_duplicate": len(matches) > 0,
            "matches": matches
        }

    def find_related(
        self,
        new_ticket: Dict[str, Any],
        existing_tickets: List[Dict[str, Any]],
        related_threshold: float = 0.60
    ) -> Dict[str, Any]:

        new_issue = self._normalize(
            new_ticket.get("issue", "")
        )
        new_customer = self._normalize(new_ticket.get("customer") or "")

        related_tickets = []
        unrelated_tickets = []

        for ticket in existing_tickets:

            existing_issue = self._normalize(
                ticket.get("issue", "")
            )

            similarity = self._similarity(
                new_issue,
                existing_issue
            )

            same_order = (
                new_ticket.get("order") is not None
                and new_ticket.get("order") == ticket.get("order")
            )

            same_customer = bool(
                new_customer
                and new_customer == self._normalize(ticket.get("customer") or "")
            )

            same_product = (
                new_ticket.get("product") is not None
                and new_ticket.get("product") == ticket.get("product")
            )

            is_related = (
                same_order
                or (same_customer and (same_product or similarity >= related_threshold))
            )

            if is_related:
                related_tickets.append({
                    "ticket_id": ticket.get("ticket_id"),
                    "similarity": round(similarity, 2),
                    "same_order": same_order,
                    "same_customer": same_customer,
                    "same_product": same_product
                })
            else:
                unrelated_tickets.append(ticket.get("ticket_id"))

        group_id = None
        if related_tickets:
            if new_ticket.get("order"):
                group_id = f"GROUP-{str(new_ticket.get('order')).upper()}"
            elif new_customer:
                group_id = f"GROUP-{re.sub(r'[^A-Z0-9]+', '_', new_customer.upper()).strip('_')}"

        return {
            "is_related": len(related_tickets) > 0,
            "group_id": group_id,
            "related_tickets": related_tickets,
            "unrelated_tickets": unrelated_tickets
        }


if __name__ == "__main__":

    detector = TicketDuplicateDetector()

    existing_tickets = [
        {
            "ticket_id": "TICKET-001",
            "customer": "John",
            "order": "ORD-12345",
            "product": "Premium Laptop",
            "issue": "Customer was charged twice"
        },
        {
            "ticket_id": "TICKET-002",
            "customer": "Sarah",
            "order": "ORD-67890",
            "product": "Wireless Mouse",
            "issue": "Mouse is not working"
        }
    ]

    new_ticket = {
        "customer": "John",
        "order": "ORD-12345",
        "product": "Premium Laptop",
        "issue": "Charged two times for my order"
    }

    print(detector.find_duplicates(new_ticket, existing_tickets))
    print(detector.find_related(new_ticket, existing_tickets))
