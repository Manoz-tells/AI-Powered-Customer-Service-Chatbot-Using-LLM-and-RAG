from difflib import get_close_matches
import os
import re
from typing import Any, Dict, List, Optional


class LanguageManager:

    DEFAULT_SUPPORTED_LANGUAGES = {
        "en": "English",
        "hi": "Hindi",
        "es": "Spanish",
        "fr": "French",
        "de": "German",
        "mixed": "Mixed Language",
    }

    def __init__(
        self,
        supported_languages: Optional[Dict[str, str]] = None,
        min_language_confidence: Optional[float] = None,
        min_intent_confidence: Optional[float] = None,
    ):
        if supported_languages is not None:
            self.SUPPORTED_LANGUAGES = dict(supported_languages)
        else:
            env_langs = os.getenv("SUPPORTED_LANGUAGES", "").strip()
            if env_langs:
                codes = [c.strip().lower() for c in env_langs.split(",") if c.strip()]
                self.SUPPORTED_LANGUAGES = {
                    code: self.DEFAULT_SUPPORTED_LANGUAGES.get(code, code.upper())
                    for code in codes
                }
                self.SUPPORTED_LANGUAGES["mixed"] = "Mixed Language"
            else:
                self.SUPPORTED_LANGUAGES = dict(self.DEFAULT_SUPPORTED_LANGUAGES)

        self.min_language_confidence = (
            float(min_language_confidence)
            if min_language_confidence is not None
            else float(os.getenv("MIN_LANGUAGE_CONFIDENCE", "0.60"))
        )
        self.min_intent_confidence = (
            float(min_intent_confidence)
            if min_intent_confidence is not None
            else float(os.getenv("MIN_INTENT_CONFIDENCE", "0.55"))
        )

        self.language_keywords = {
            "en": [
                "the", "is", "are", "my", "order", "refund", "payment",
                "help", "please", "what", "how", "when", "where", "why",
                "account", "charged", "twice", "issue", "problem", "status",
                "cancel", "return", "policy", "error", "support", "hello", "hi"
            ],
            "hi": [
                "hai", "hain", "mujhe", "mera", "meri", "mere", "aap",
                "kya", "nahi", "chahiye", "kripya", "madad", "aaya",
                "paise", "kat", "gaye", "dhanyawad", "shukriya", "bhai",
                "jaldi", "turant", "dikkat", "samasya", "karo", "karein"
            ],
            "es": [
                "hola", "gracias", "quiero", "necesito", "pedido", "problema",
                "ayuda", "por", "favor", "reembolso", "pago", "cuenta",
                "doble", "donde", "esta", "mi", "urgente", "cancelar"
            ],
            "fr": [
                "bonjour", "merci", "je", "besoin", "commande", "probleme",
                "problème", "aide", "remboursement", "paiement", "compte",
                "mon", "ma", "avec", "facture", "facturé", "annuler", "svp"
            ],
            "de": [
                "hallo", "danke", "ich", "brauche", "bestellung", "problem",
                "hilfe", "rueckerstattung", "rückerstattung", "zahlung",
                "konto", "mein", "meine", "bitte", "dringend", "stornieren"
            ],
        }

        self.intent_keywords = {
            "refund_request": ["refund", "reembolso", "remboursement", "rückerstattung", "paise", "wapas", "charged twice", "double"],
            "order_status": ["order", "track", "delivery", "aaya", "pedido", "commande", "bestellung", "status"],
            "account_security": ["hacked", "compromised", "unauthorized", "login", "lockout", "password", "cuenta", "compte", "konto"],
            "technical_support": ["error", "err", "broken", "not working", "crash", "bug", "dikkat", "problème", "fehler"],
            "policy_inquiry": ["policy", "hours", "warranty", "return", "how", "what", "when", "kya", "como", "comment"],
        }

        self.typo_vocabulary = [
            "refund", "order", "payment", "account", "charged", "twice",
            "urgent", "problem", "issue", "policy", "support", "error",
            "invoice", "receipt", "warranty", "cancel", "tracking", "status",
            "help", "duplicate", "compromised", "unauthorized", "password"
        ]

    def normalize_typos(self, message: str) -> str:
        """Correct minor spelling mistakes while preserving IDs, codes, and names."""
        if not message:
            return ""
        tokens = message.split()
        corrected = []
        for token in tokens:
            # Never touch codes, numbers, emails, or capitalized proper nouns
            if (
                any(ch.isdigit() for ch in token)
                or "-" in token
                or "@" in token
                or (len(token) > 1 and token[0].isupper())
            ):
                corrected.append(token)
                continue

            clean = re.sub(r"[^a-zA-Z]", "", token).lower()
            if len(clean) >= 4 and clean not in self.typo_vocabulary:
                matches = get_close_matches(clean, self.typo_vocabulary, n=1, cutoff=0.80)
                if matches:
                    corrected.append(token.lower().replace(clean, matches[0]))
                    continue
            corrected.append(token)
        return " ".join(corrected)

    def _has_devanagari(self, text: str) -> bool:
        return bool(re.search(r"[\u0900-\u097F]", text))

    def detect_language(self, message: str):
        if not message or not message.strip():
            return "en", 0.0

        text = message.lower()
        devanagari = self._has_devanagari(message)

        scores = {
            language: sum(
                1 for word in keywords
                if re.search(r"\b" + re.escape(word) + r"\b", text)
            )
            for language, keywords in self.language_keywords.items()
        }
        if devanagari:
            scores["hi"] = scores.get("hi", 0) + 3

        # Prioritize non-English languages when tied or strong Hinglish/code-switching
        non_en_langs = {k: v for k, v in scores.items() if k != "en"}
        best_non_en = max(non_en_langs, key=non_en_langs.get) if non_en_langs else None

        total_hits = sum(scores.values())
        if total_hits == 0:
            # Ambiguous / gibberish check
            alpha_tokens = re.findall(r"[a-zA-Z]+", text)
            if not alpha_tokens or len(text.strip()) < 4:
                return "en", 0.35
            vowel_tokens = [t for t in alpha_tokens if re.search(r"[aeiou]", t)]
            if len(vowel_tokens) < len(alpha_tokens) * 0.5:
                return "en", 0.40
            return "en", 0.50

        if best_non_en and scores[best_non_en] >= 2:
            detected = best_non_en
        elif best_non_en and scores[best_non_en] > scores.get("en", 0):
            detected = best_non_en
        else:
            detected = max(scores, key=scores.get)

        confidence = min(
            0.99,
            0.70 + (scores[detected] / max(total_hits, 1)) * 0.29
        )
        return detected, round(confidence, 2)

    def detect_mixed_language(self, message: str) -> bool:
        text = message.lower()
        detected_languages = []

        if self._has_devanagari(message):
            detected_languages.append("hi")

        for language, keywords in self.language_keywords.items():
            if language in detected_languages:
                continue
            hits = sum(
                1 for word in keywords
                if re.search(r"\b" + re.escape(word) + r"\b", text)
            )
            if hits >= 1:
                detected_languages.append(language)

        return len(detected_languages) > 1

    def detect_intent(self, message: str):
        normalized = self.normalize_typos(message).lower()
        scores = {
            intent: sum(1 for kw in kws if kw in normalized)
            for intent, kws in self.intent_keywords.items()
        }
        best_intent = max(scores, key=scores.get)
        best_score = scores[best_intent]
        if best_score == 0:
            return "general_inquiry", 0.45
        conf = min(0.98, 0.60 + 0.12 * best_score)
        return best_intent, round(conf, 2)

    def extract_identifiers(self, message: str) -> List[str]:
        patterns = [
            r"\bORD[-_][A-Z0-9-]+\b",
            r"\bTICKET[-_][A-Z0-9-]+\b",
            r"\bPRD[-_][A-Z0-9-]+\b",
            r"\bERR[-_]\d+\b",
            r"\b[A-Z]{2,5}-\d{3,}\b",
            r"\b\d{10,}\b"
        ]

        identifiers = []
        for pattern in patterns:
            identifiers.extend(re.findall(pattern, message, re.IGNORECASE))
        return list(dict.fromkeys(identifiers))

    def extract_preserved_entities(self, message: str) -> Dict[str, List[str]]:
        names = re.findall(
            r"\b(?:my\s+name\s+is|mera\s+naam|soy|je\s+m['’]?appelle)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)",
            message,
            re.IGNORECASE,
        )
        dates = re.findall(r"\b\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b", message)
        return {
            "identifiers": self.extract_identifiers(message),
            "names": names,
            "dates": dates,
        }

    def detect_multiple_requests(self, message: str) -> List[str]:
        if not message:
            return []
        parts = re.split(r"(?:;|\band\s+also\b|\balso\b|\baur\b|\by\s+tambi[eé]n\b)", message, flags=re.IGNORECASE)
        cleaned = [p.strip(" .") for p in parts if len(p.strip(" .")) >= 4]
        return cleaned if len(cleaned) > 1 else [message.strip()]

    def detect_correction(self, message: str) -> Optional[str]:
        if not message:
            return None
        match = re.search(
            r"\b(?:actually|sorry,?\s*i\s+meant|correction|instead\s+of\s+\S+,?\s*it\s+is|nahi\s+matlab)\b[:\s-]*(.+)$",
            message,
            re.IGNORECASE,
        )
        return match.group(1).strip() if match else None

    def process_message(self, message: str) -> Dict[str, Any]:
        normalized_message = self.normalize_typos(message)
        language, confidence = self.detect_language(normalized_message)
        mixed_language = self.detect_mixed_language(message)
        intent, intent_confidence = self.detect_intent(normalized_message)

        if mixed_language:
            language_name = "Mixed Language"
        else:
            language_name = self.SUPPORTED_LANGUAGES.get(language, "English")

        identifiers = self.extract_identifiers(message)
        preserved_entities = self.extract_preserved_entities(message)
        requests = self.detect_multiple_requests(message)
        correction = self.detect_correction(message)

        needs_clarification = (
            confidence < self.min_language_confidence
            or intent_confidence < self.min_intent_confidence
        )
        clarification_message = None
        if needs_clarification:
            clarification_message = (
                "Could you please clarify your request and preferred language "
                "(e.g., include your order ID or describe the issue in a bit more detail)?"
            )

        return {
            "language": language,
            "language_name": language_name,
            "confidence": confidence,
            "mixed_language": mixed_language,
            "intent": intent,
            "intent_confidence": intent_confidence,
            "needs_clarification": needs_clarification,
            "clarification_message": clarification_message,
            "normalized_message": normalized_message,
            "identifiers": identifiers,
            "preserved_entities": preserved_entities,
            "requests": requests,
            "correction": correction,
        }
