from typing import Dict, Any, List

from dotenv import load_dotenv

import json
import re

from llm_config import create_gemini_llm


load_dotenv()


class SentimentAnalyzer:

    def __init__(self):

        self.llm = create_gemini_llm(temperature=0.0)

    # ========================================================
    # LOCAL FALLBACK SENTIMENT ANALYSIS
    # ========================================================

    def _fallback_analyze(
        self,
        message: str,
        conversation_history: List[str] = None
    ) -> Dict[str, Any]:

        text = message.lower()

        history_text = " ".join(
            conversation_history[-10:]
            if conversation_history
            else []
        ).lower()

        combined_text = (
            history_text + " " + text
        )

        # ----------------------------------------------------
        # URGENT (Multilingual)
        # ----------------------------------------------------

        urgent_patterns = [
            r"\burgent\b",
            r"\basap\b",
            r"\bimmediately\b",
            r"\bimmediate\b",
            r"\bemergency\b",
            r"\bright now\b",
            r"\bcritical\b",
            r"\btime[- ]critical\b",
            r"\bjaldi\b",
            r"\bturant\b",
            r"\babhi\b",
            r"\burgente\b",
            r"\binmediatamente\b",
            r"\bahora mismo\b",
            r"\bimm[eé]diatement\b",
            r"\bdringend\b",
            r"\bsofort\b",
            r"तुरंत",
            r"जल्दी",
            r"अभी",
        ]

        if any(
            re.search(pattern, text)
            for pattern in urgent_patterns
        ):

            return {
                "sentiment": "urgent",
                "confidence": 0.90,
                "reason": (
                    "The message contains language "
                    "indicating an urgent issue."
                )
            }

        # ----------------------------------------------------
        # SARCASM (Multilingual, context-aware)
        # ----------------------------------------------------

        strong_sarcastic_patterns = [
            r"yeah right",
            r"thanks for nothing",
            r"what a surprise",
            r"just what i needed",
            r"oh great.*another",
            r"wow.*great",
            r"claro que s[ií]",
            r"gracias por nada",
            r"merci pour rien",
            r"wah kya baat",
            r"/s\b",
        ]

        ambiguous_praise_patterns = [
            r"\bgreat job\b",
            r"\bbrilliant\b",
            r"\bnice job\b",
        ]

        negative_context_cues = [
            r"\bstill\b",
            r"\bbroken\b",
            r"\bfailed\b",
            r"\bnothing\b",
            r"\bworst\b",
            r"\bagain\b",
            r"\berror\b",
            r"\bissue\b",
            r"\bproblem\b",
            r"\bwait",
            r"\bcharged\b",
            r"\bnot\b",
            r"\bnahi\b",
        ]

        is_strong_sarcasm = any(
            re.search(pattern, text)
            for pattern in strong_sarcastic_patterns
        )
        is_contextual_sarcasm = (
            any(re.search(pattern, text) for pattern in ambiguous_praise_patterns)
            and any(re.search(cue, combined_text) for cue in negative_context_cues)
        )

        if is_strong_sarcasm or is_contextual_sarcasm:

            return {
                "sentiment": "sarcastic",
                "confidence": 0.80,
                "reason": (
                    "The message contains wording "
                    "that may indicate sarcasm."
                )
            }

        # ----------------------------------------------------
        # FRUSTRATED (Multilingual)
        # ----------------------------------------------------

        frustrated_patterns = [
            r"\bfrustrat",
            r"\bangry\b",
            r"\bannoyed\b",
            r"\bridiculous\b",
            r"\bterrible\b",
            r"\bworst\b",
            r"\buseless\b",
            r"\bnobody\b",
            r"\bno one\b",
            r"\bstill not\b",
            r"\bstill hasn't\b",
            r"\bnot fixed\b",
            r"\bhow many times\b",
            r"\balready contacted\b",
            r"\bpareshan\b",
            r"\bbekaar\b",
            r"\bkitni baar\b",
            r"\bfrustrado\b",
            r"\bmolesto\b",
            r"\bfrustr[eé]\b",
            r"\bfrustriert\b",
            r"परेशान",
            r"बेकार",
        ]

        if any(
            re.search(pattern, combined_text)
            for pattern in frustrated_patterns
        ):

            return {
                "sentiment": "frustrated",
                "confidence": 0.85,
                "reason": (
                    "The message or recent conversation "
                    "indicates repeated dissatisfaction."
                )
            }

        # ----------------------------------------------------
        # NEGATIVE (Multilingual)
        # ----------------------------------------------------

        negative_patterns = [
            r"\bproblem\b",
            r"\bissue\b",
            r"\bwrong\b",
            r"\bfailed\b",
            r"\bfailure\b",
            r"\bnot working\b",
            r"\bcancel\b",
            r"\bcomplaint\b",
            r"\bdisappointed\b",
            r"\bunauthorized\b",
            r"\bcharged twice\b",
            r"\bcharged again\b",
            r"\bbilled twice\b",
            r"\bdouble charged\b",
            r"\bdikkat\b",
            r"\bgalat\b",
            r"\bnahi aaya\b",
            r"\bnahi chala\b",
            r"\bproblema\b",
            r"\bcobrado dos veces\b",
            r"\bprobl[eè]me\b",
            r"\bfactur[eé] deux fois\b",
            r"\bfehler\b",
            r"\bdoppelt\b",
            r"समस्या",
            r"गलत",
        ]

        if any(
            re.search(pattern, combined_text)
            for pattern in negative_patterns
        ):

            return {
                "sentiment": "negative",
                "confidence": 0.80,
                "reason": (
                    "The message indicates a problem "
                    "or dissatisfaction."
                )
            }

        # ----------------------------------------------------
        # POSITIVE (Multilingual)
        # ----------------------------------------------------

        positive_patterns = [
            r"\bthank you\b",
            r"\bthanks\b",
            r"\bgreat\b",
            r"\bexcellent\b",
            r"\bperfect\b",
            r"\bawesome\b",
            r"\bhelpful\b",
            r"\bappreciate\b",
            r"\bgood job\b",
            r"\bbrilliant\b",
            r"\bnice job\b",
            r"\bdhanyawad\b",
            r"\bshukriya\b",
            r"\bbahut achha\b",
            r"\bgracias\b",
            r"\bexcelente\b",
            r"\bmerci\b",
            r"\bparfait\b",
            r"\bdanke\b",
            r"\bausgezeichnet\b",
            r"धन्यवाद",
            r"शुक्रिया",
        ]

        if any(
            re.search(pattern, text)
            for pattern in positive_patterns
        ):

            return {
                "sentiment": "positive",
                "confidence": 0.85,
                "reason": (
                    "The message contains positive "
                    "or appreciative language."
                )
            }

        # ----------------------------------------------------
        # NEUTRAL
        # ----------------------------------------------------

        return {
            "sentiment": "neutral",
            "confidence": 0.75,
            "reason": (
                "No strong emotional or urgent "
                "language was detected."
            )
        }

    # ========================================================
    # MAIN ANALYSIS
    # ========================================================

    def analyze(
        self,
        message: str,
        conversation_history: List[str] = None
    ) -> Dict[str, Any]:

        if conversation_history is None:
            conversation_history = []

        if self.llm is None:
            fallback_result = self._fallback_analyze(
                message=message,
                conversation_history=conversation_history
            )
            fallback_result["fallback"] = True
            fallback_result["error"] = (
                "Gemini API key not configured."
            )
            return fallback_result

        # Only use the most recent 10 messages.
        recent_history = conversation_history[-10:]

        history_text = "\n".join(
            f"Message {i + 1}: {msg}"
            for i, msg in enumerate(recent_history)
        )

        if not history_text:
            history_text = "No previous conversation."

        prompt = f"""
You are a multilingual customer service sentiment classifier.

Analyze the customer's CURRENT message together with the recent
CONVERSATION HISTORY in any language (including English, Hindi, Hinglish,
Spanish, French, German, or mixed-language messages).

Classify the overall customer state into EXACTLY ONE category:

positive
neutral
negative
frustrated
urgent
sarcastic

Return ONLY valid JSON in this exact format:

{{
    "sentiment": "category",
    "confidence": 0.0,
    "reason": "short explanation"
}}

Rules:

- confidence must be between 0.0 and 1.0
- urgent means the customer indicates an immediate or time-critical problem
- frustrated means clear anger, repeated complaints, or strong dissatisfaction
- sarcastic means criticism expressed through irony or sarcastic wording
- Consider repeated complaints in the conversation history.
- A calm current message can still indicate an unresolved negative situation
  when the history clearly shows continuing problems.
- Do not invent information.

CONVERSATION HISTORY:

{history_text}

CURRENT MESSAGE:

{message}
"""

        try:

            response = self.llm.invoke(
                prompt
            )

            text = response.content

            if isinstance(text, list):

                text = "".join(
                    block.get("text", "")
                    for block in text
                    if isinstance(block, dict)
                )

            text = text.strip()

            if text.startswith("```"):

                text = text.replace(
                    "```json",
                    ""
                )

                text = text.replace(
                    "```",
                    ""
                )

                text = text.strip()

            result = json.loads(text)

            sentiment = result.get(
                "sentiment",
                "neutral"
            )

            confidence = float(
                result.get(
                    "confidence",
                    0.0
                )
            )

            reason = result.get(
                "reason",
                ""
            )

            valid_sentiments = {
                "positive",
                "neutral",
                "negative",
                "frustrated",
                "urgent",
                "sarcastic"
            }

            if sentiment not in valid_sentiments:

                sentiment = "neutral"

            confidence = max(
                0.0,
                min(
                    1.0,
                    confidence
                )
            )

            return {
                "sentiment": sentiment,
                "confidence": confidence,
                "reason": reason,
                "fallback": False
            }

        # ====================================================
        # GEMINI FAILURE
        # ====================================================

        except Exception as error:

            error_text = str(
                error
            ).lower()

            if (
                "429" in error_text
                or "resource_exhausted" in error_text
                or "quota" in error_text
                or "503" in error_text
                or "unavailable" in error_text
                or "404" in error_text
                or "not_found" in error_text
            ):

                fallback_result = (
                    self._fallback_analyze(
                        message=message,
                        conversation_history=(
                            conversation_history
                        )
                    )
                )

                fallback_result["fallback"] = True

                fallback_result["error"] = (
                    "Gemini service temporarily unavailable."
                )

                return fallback_result

            # ------------------------------------------------
            # Invalid Gemini JSON
            # ------------------------------------------------

            if (
                isinstance(
                    error,
                    (
                        json.JSONDecodeError,
                        ValueError,
                        TypeError
                    )
                )
            ):

                fallback_result = (
                    self._fallback_analyze(
                        message=message,
                        conversation_history=(
                            conversation_history
                        )
                    )
                )

                fallback_result["fallback"] = True

                return fallback_result

            # ------------------------------------------------
            # Unexpected error
            # ------------------------------------------------

            raise


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    analyzer = SentimentAnalyzer()

    history = [
        "My payment was charged twice.",
        "I already contacted support about this.",
        "Nobody has fixed the duplicate payment.",
        "I have been waiting for a solution."
    ]

    current_message = (
        "Can you please check it again?"
    )

    result = analyzer.analyze(
        current_message,
        history
    )

    print(
        json.dumps(
            result,
            indent=2
        )
    )