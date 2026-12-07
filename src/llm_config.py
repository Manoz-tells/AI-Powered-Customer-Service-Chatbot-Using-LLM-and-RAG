import os
from typing import Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "hkunlp/instructor-large"

_PLACEHOLDER_KEYS = {
    "",
    "your_api_key_here",
    "your_gemini_api_key_here",
}


def get_gemini_api_key() -> Optional[str]:
    """Return a configured Gemini/Google API key, or None if unset."""
    raw_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    cleaned = raw_key.strip()
    if cleaned.lower() in _PLACEHOLDER_KEYS:
        return None
    return cleaned


def get_gemini_model() -> str:
    """Return the configured Gemini model name."""
    return (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()


def get_embedding_model() -> str:
    """Return the configured HuggingFace embedding model name."""
    return (os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip()


def create_gemini_llm(
    temperature: float = 0.1,
) -> Optional[ChatGoogleGenerativeAI]:
    """Create a ChatGoogleGenerativeAI client if an API key is configured."""
    api_key = get_gemini_api_key()
    if not api_key:
        return None

    return ChatGoogleGenerativeAI(
        model=get_gemini_model(),
        temperature=temperature,
        google_api_key=api_key,
    )
