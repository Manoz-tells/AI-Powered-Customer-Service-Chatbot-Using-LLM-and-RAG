import re


class EvidenceComparator:
    """
    Compares extracted evidence from customer files with
    information provided in the customer's message across all fields.
    """

    def normalize(self, value):
        if value is None:
            return ""

        return re.sub(
            r"[^a-zA-Z0-9]",
            "",
            str(value)
        ).lower()

    def normalize_amount(self, value) -> str:
        """Normalize monetary values across currencies and decimal formatting."""
        if value is None:
            return ""
        cleaned = re.sub(r"(?:₹|\$|€|£|rs\.?|inr|,|\s)", "", str(value), flags=re.IGNORECASE)
        try:
            return f"{float(cleaned):.2f}"
        except ValueError:
            return self.normalize(value)

    def normalize_date(self, value) -> str:
        if value is None:
            return ""
        parts = re.findall(r"\d+", str(value))
        if len(parts) == 3:
            if len(parts[0]) == 4:
                return f"{parts[0]}-{int(parts[1]):02d}-{int(parts[2]):02d}"
            return f"{parts[2]}-{int(parts[1]):02d}-{int(parts[0]):02d}"
        return self.normalize(value)

    def compare_field(self, field_name, evidence_values, message):
        message_normalized = self.normalize(message)

        if not evidence_values:
            return {
                "field": field_name,
                "status": "MISSING_EVIDENCE",
                "evidence": []
            }

        matches = []
        conflicts = []
        not_provided = []

        if field_name == "amounts":
            customer_amounts = re.findall(
                r"(?:₹|\$|€|£|Rs\.?|INR)\s*[\d,]+(?:\.\d{1,2})?",
                message,
                re.IGNORECASE
            )
            ev_norms = {self.normalize_amount(v) for v in evidence_values}
            cust_norms = {self.normalize_amount(a) for a in customer_amounts}

            for value in evidence_values:
                if self.normalize_amount(value) in cust_norms or self.normalize(value) in message_normalized:
                    matches.append(value)
                else:
                    not_provided.append(value)

            for amount in customer_amounts:
                if self.normalize_amount(amount) not in ev_norms:
                    conflicts.append(amount)

        elif field_name == "order_ids":
            customer_orders = re.findall(
                r"\b(?:order[\s_-]*id|order)[\s:#-]*([A-Z0-9-]{4,})\b|\b(ORD[-_][A-Z0-9-]{3,})\b",
                message,
                re.IGNORECASE
            )
            flat_orders = [g1 or g2 for g1, g2 in customer_orders if (g1 or g2)]
            ev_norms = {self.normalize(v) for v in evidence_values}

            for value in evidence_values:
                if self.normalize(value) in message_normalized:
                    matches.append(value)
                else:
                    not_provided.append(value)

            for order in flat_orders:
                if self.normalize(order) not in ev_norms:
                    conflicts.append(order)

        elif field_name == "dates":
            customer_dates = re.findall(r"\b\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b", message)
            ev_norms = {self.normalize_date(v) for v in evidence_values}
            cust_norms = {self.normalize_date(d) for d in customer_dates}

            for value in evidence_values:
                if self.normalize_date(value) in cust_norms or self.normalize(value) in message_normalized:
                    matches.append(value)
                else:
                    not_provided.append(value)

            for dt in customer_dates:
                if self.normalize_date(dt) not in ev_norms:
                    conflicts.append(dt)

        elif field_name == "error_codes":
            customer_errors = re.findall(
                r"\b(ERR[-_][A-Z0-9]+)\b|\b(?:error[\s_-]*code)[\s:_-]*([A-Z0-9-]{2,})\b",
                message,
                re.IGNORECASE
            )
            flat_errs = [g1 or g2 for g1, g2 in customer_errors if (g1 or g2)]
            ev_norms = {self.normalize(v) for v in evidence_values}

            for value in evidence_values:
                if self.normalize(value) in message_normalized:
                    matches.append(value)
                else:
                    not_provided.append(value)

            for err in flat_errs:
                if self.normalize(err) not in ev_norms:
                    conflicts.append(err)

        else:
            # product_names or general text fields
            for value in evidence_values:
                if self.normalize(value) in message_normalized:
                    matches.append(value)
                else:
                    not_provided.append(value)

            if field_name == "product_names":
                explicit_products = re.findall(
                    r"\b(?:product|item)\s*:\s*([^\n.,;]+)",
                    message,
                    re.IGNORECASE
                )
                ev_norms = {self.normalize(v) for v in evidence_values}
                for prod in explicit_products:
                    if self.normalize(prod) not in ev_norms:
                        conflicts.append(prod.strip())

        if conflicts:
            status = "CONFLICT"
        elif matches:
            status = "MATCH"
        else:
            status = "NOT_PROVIDED"

        return {
            "field": field_name,
            "status": status,
            "evidence": evidence_values,
            "matches": matches,
            "conflicts": conflicts,
            "not_provided": not_provided
        }

    def compare(self, customer_message, evidence):
        if not customer_message:
            return {
                "status": "CLARIFICATION_REQUIRED",
                "reason": "CUSTOMER_MESSAGE_MISSING",
                "fields": []
            }

        if not evidence:
            return {
                "status": "CLARIFICATION_REQUIRED",
                "reason": "EVIDENCE_MISSING",
                "fields": []
            }

        fields = [
            self.compare_field("order_ids", evidence.get("order_ids", []), customer_message),
            self.compare_field("dates", evidence.get("dates", []), customer_message),
            self.compare_field("amounts", evidence.get("amounts", []), customer_message),
            self.compare_field("product_names", evidence.get("product_names", []), customer_message),
            self.compare_field("error_codes", evidence.get("error_codes", []), customer_message),
        ]

        conflicts = [field for field in fields if field["status"] == "CONFLICT"]
        matches = [field for field in fields if field["status"] == "MATCH"]

        if conflicts:
            overall_status = "CONFLICT_DETECTED"
            reason = "Evidence conflicts with customer message."
        elif matches:
            overall_status = "EVIDENCE_MATCHED"
            reason = "Evidence matches available customer information."
        else:
            overall_status = "CLARIFICATION_REQUIRED"
            reason = "Insufficient information to verify evidence."

        return {
            "status": overall_status,
            "reason": reason,
            "fields": fields
        }
