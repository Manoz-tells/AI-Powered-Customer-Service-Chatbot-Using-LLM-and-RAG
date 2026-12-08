import json
import re
from typing import Dict, Any, List

from dotenv import load_dotenv

from llm_config import create_gemini_llm


load_dotenv()


class TicketExtractor:

    def __init__(self):
        self.llm = create_gemini_llm(temperature=0.0)

    def _parse_response(
        self,
        response_text: str
    ) -> Dict[str, Any]:

        response_text = response_text.strip()

        if response_text.startswith("```"):
            response_text = re.sub(
                r"^```(?:json)?\s*",
                "",
                response_text
            )
            response_text = re.sub(
                r"\s*```$",
                "",
                response_text
            )

        try:
            data = json.loads(response_text)

        except json.JSONDecodeError:

            return {
                "customer": None,
                "order": None,
                "product": None,
                "issue": None,
                "evidence": None,
                "contact_details": None
            }

        fields = [
            "customer",
            "order",
            "product",
            "issue",
            "evidence",
            "contact_details"
        ]

        return {
            field: data.get(field)
            for field in fields
        }

    def _fallback_extract(
        self,
        message: str,
        conversation_history: List[str] = None
    ) -> Dict[str, Any]:
        """Deterministic regex-based ticket field extraction fallback."""
        recent_history = (conversation_history or [])[-10:]
        combined = "\n".join(recent_history + [message or ""])

        customer = None
        name_patterns = [
            r"\bmy\s+name\s+is\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)",
            r"\bi['’]?m\s+([A-Z][a-zA-Z]+)\b",
            r"\bthis\s+is\s+([A-Z][a-zA-Z]+)\b",
        ]
        for pattern in name_patterns:
            match = re.search(pattern, combined, re.IGNORECASE)
            if match:
                candidate = match.group(1).strip()
                if candidate.lower() not in {"calling", "writing", "reaching", "having", "facing"}:
                    customer = candidate.title() if candidate.islower() else candidate
                    break

        order = None
        order_stop_words = {
            "FAILED", "PLEASE", "TODAY", "ISSUE", "STATUS",
            "DETAILS", "CONFIRMED", "CANCELLED", "CANCELED", "AGAIN"
        }
        for order_match in re.finditer(
            r"\b(?:ORD[-_][A-Z0-9-]+|order(?:\s*(?:id|number|#))?[:#\s-]+([A-Z0-9-]{4,}))\b",
            combined,
            re.IGNORECASE,
        ):
            candidate = order_match.group(1) or order_match.group(0)
            if candidate.upper() in order_stop_words:
                continue
            if not any(ch.isdigit() for ch in candidate):
                continue
            order = candidate
            break

        product = None
        product_stop_words = {
            "monday", "tuesday", "wednesday", "thursday",
            "friday", "saturday", "sunday", "today", "tomorrow", "yesterday"
        }
        product_patterns = [
            r"\bproduct\s*:\s*([^\n.,;]+)",
            r"\bitem\s*:\s*([^\n.,;]+)",
            r"\bfor\s+(?:the\s+|my\s+)?([A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9]+){0,3})\b",
            r"\bmy\s+([A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9]+){1,3})\s+(?:was|is|has|stopped|won't|didn't)\b",
        ]
        for pattern in product_patterns:
            match = re.search(pattern, combined)
            if match:
                candidate = match.group(1).strip()
                if order and candidate.upper() == order.upper():
                    continue
                if candidate.lower() in product_stop_words:
                    continue
                if customer and candidate.lower() == customer.lower():
                    continue
                product = candidate
                break

        email_match = re.search(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            combined,
        )
        phone_match = re.search(
            r"(?<!\d)(?:\+?\d[\d\s().-]{8,}\d)(?!\d)",
            combined,
        )
        contact_details = (
            email_match.group(0)
            if email_match
            else (phone_match.group(0).strip() if phone_match else None)
        )

        evidence = None
        evidence_match = re.search(
            r"([^.!?\n]*\b(?:invoice|receipt|screenshot|statement|pdf|photo|image|attachment)\b[^.!?\n]*)",
            combined,
            re.IGNORECASE,
        )
        if evidence_match:
            evidence = evidence_match.group(1).strip()

        cleaned_msg = " ".join((message or "").split()).strip()
        is_contact_only = bool(
            cleaned_msg
            and (email_match or phone_match)
            and len(cleaned_msg.split()) <= 5
            and recent_history
        )
        if is_contact_only:
            issue = " ".join(str(recent_history[0]).split()).strip() or cleaned_msg
        else:
            issue = cleaned_msg or None

        return {
            "customer": customer,
            "order": order,
            "product": product,
            "issue": issue,
            "evidence": evidence,
            "contact_details": contact_details,
        }

    def extract(
        self,
        message: str,
        conversation_history: List[str] = None
    ) -> Dict[str, Any]:

        if conversation_history is None:
            conversation_history = []

        if self.llm is None:
            return self._fallback_extract(
                message=message,
                conversation_history=conversation_history
            )

        recent_history = conversation_history[-10:]

        history_text = "\n".join(
            recent_history
        )

        prompt = f"""
Extract support-ticket information from the current
customer message and the recent conversation history.

Use the conversation history to recover information that
the customer has already provided.

Return ONLY valid JSON.

Use exactly these fields:
- customer
- order
- product
- issue
- evidence
- contact_details

If a value is not available anywhere in the conversation,
return null.

Never invent or guess missing information.

RECENT CONVERSATION:
{history_text}

CURRENT CUSTOMER MESSAGE:
{message}
"""

        try:
            response = self.llm.invoke(prompt)

            if isinstance(response.content, str):

                response_text = response.content

            else:

                response_text = "".join(
                    block.get("text", "")
                    for block in response.content
                    if isinstance(block, dict)
                )

            parsed = self._parse_response(
                response_text
            )
            if any(parsed.values()):
                return parsed
            return self._fallback_extract(
                message=message,
                conversation_history=conversation_history
            )
        except Exception:
            return self._fallback_extract(
                message=message,
                conversation_history=conversation_history
            )


if __name__ == "__main__":

    extractor = TicketExtractor()

    history = [
        """
        Hi, my name is John.
        My order ORD-12345 for the Premium Laptop
        was charged twice.
        I have an invoice showing both identical charges.
        You can contact me at john@example.com.
        """
    ]

    message = """
    I'm John again. My Premium Laptop was charged twice.
    Please help me resolve this.
    """

    ticket = extractor.extract(
        message=message,
        conversation_history=history
    )

    print(json.dumps(ticket, indent=2))