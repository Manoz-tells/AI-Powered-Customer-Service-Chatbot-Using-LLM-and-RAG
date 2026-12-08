from typing import Dict, Any
import re

from pii_masker import PIIMasker


class TicketHandoff:

    def __init__(self):
        self.pii_masker = PIIMasker()

    def _mask_email(self, email: str) -> str:

        if "@" not in email:
            return email

        username, domain = email.split("@", 1)

        if len(username) <= 2:
            masked_username = "*" * len(username)
        else:
            masked_username = (
                username[0]
                + "*" * (len(username) - 2)
                + username[-1]
            )

        return masked_username + "@" + domain

    def _mask_phone(self, phone: str) -> str:

        digits = re.sub(r"\D", "", phone)

        if len(digits) <= 4:
            return "*" * len(digits)

        return "*" * (len(digits) - 4) + digits[-4:]

    def _mask_sensitive_text(self, text: str) -> str:

        if not text:
            return text

        text = str(text)

        # Mask payment & banking tokens first before partial email/phone rules
        text = self.pii_masker.mask_cvv(text)
        text = self.pii_masker.mask_card_number(text)
        text = self.pii_masker.mask_account_number(text)

        # Mask UPI handles (exclude emails containing a dot in the domain)
        text = re.sub(
            r"\b[A-Za-z0-9._-]{2,}@[A-Za-z]{2,}\b(?!\.[A-Za-z]{2,})",
            "[UPI_MASKED]",
            text
        )

        email_pattern = (
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\."
            r"[A-Za-z]{2,}\b"
        )

        text = re.sub(
            email_pattern,
            lambda match: self._mask_email(match.group()),
            text
        )

        date_pattern = re.compile(
            r"\b(?:\d{4}[/-]\d{1,2}[/-]\d{1,2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b"
        )

        def _mask_phone_match(match):
            token = match.group()
            if date_pattern.fullmatch(token.strip()):
                return token
            return self._mask_phone(token)

        phone_pattern = r"(?<!\d)\+?\d[\d\s().-]{7,}\d(?!\d)"

        text = re.sub(
            phone_pattern,
            _mask_phone_match,
            text
        )

        return text

    def create_summary(
        self,
        ticket: Dict[str, Any]
    ) -> Dict[str, Any]:

        summary = {
            "customer": self._mask_sensitive_text(
                ticket.get("customer")
            ),
            "order": self._mask_sensitive_text(
                ticket.get("order")
            ),
            "product": self._mask_sensitive_text(
                ticket.get("product")
            ),
            "issue": self._mask_sensitive_text(
                ticket.get("issue")
            ),
            "evidence": self._mask_sensitive_text(
                ticket.get("evidence")
            ),
            "contact_details": self._mask_sensitive_text(
                ticket.get("contact_details")
            ),
            "priority": ticket.get("priority"),
            "status": ticket.get("status", "open"),
            "group_id": ticket.get("group_id"),
        }

        return summary


if __name__ == "__main__":

    handoff = TicketHandoff()

    sample_ticket = {
        "customer": "John",
        "order": "ORD-12345",
        "product": "Premium Laptop",
        "issue": "Customer charged twice; card 4111-2222-3333-4444 CVV: 123",
        "evidence": "Invoice attached",
        "contact_details": "john@example.com",
        "priority": "high",
        "status": "open"
    }

    print(handoff.create_summary(sample_ticket))
