from collections import Counter
import json
import math
import os
from pathlib import Path
import re
from typing import Callable, Optional

from langchain_core.documents import Document
import numpy as np

from llm_config import get_gemini_api_key


LOCAL_INDEX_FILENAME = "local_kb_index.json"


def _embed_texts_with_gemini(texts: list[str]) -> Optional[list[list[float]]]:
    """Generate embeddings via Gemini API if configured, else return None."""
    if not texts:
        return []

    api_key = get_gemini_api_key()
    if not api_key:
        return None

    try:
        from google import genai

        model_name = (
            os.getenv("GEMINI_EMBEDDING_MODEL") or "gemini-embedding-001"
        ).strip()
        client = genai.Client(api_key=api_key)
        result = client.models.embed_content(
            model=model_name,
            contents=texts,
        )
        embeddings = getattr(result, "embeddings", None)
        if not embeddings or len(embeddings) != len(texts):
            return None
        return [list(emb.values) for emb in embeddings]
    except Exception:
        return None


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _lexical_score(query: str, content: str) -> float:
    """Compute normalized token-overlap similarity with an exact-phrase bonus."""
    q_tokens = _tokenize(query)
    d_tokens = _tokenize(content)
    if not q_tokens or not d_tokens:
        return 0.0

    q_counts = Counter(q_tokens)
    d_counts = Counter(d_tokens)
    overlap = sum(
        q_counts[token] * d_counts[token]
        for token in q_counts.keys() & d_counts.keys()
    )
    denom = math.sqrt(len(q_tokens) * len(d_tokens))
    score = overlap / denom if denom else 0.0

    cleaned_query = " ".join(query.strip().lower().split())
    if cleaned_query and cleaned_query in " ".join(content.lower().split()):
        score += 0.25

    return score


def build_local_kb_index(
    documents: list[Document],
    index_dir: Path | str,
) -> Path:
    """Persist KB documents (and optional Gemini embeddings) as a local JSON index."""
    target_dir = Path(index_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    index_file = target_dir / LOCAL_INDEX_FILENAME

    embeddings = _embed_texts_with_gemini([doc.page_content for doc in documents])
    model_used = (
        (os.getenv("GEMINI_EMBEDDING_MODEL") or "gemini-embedding-001").strip()
        if embeddings is not None
        else "lexical"
    )

    entries = []
    for idx, doc in enumerate(documents):
        entry = {
            "page_content": doc.page_content,
            "metadata": dict(doc.metadata or {}),
        }
        if embeddings is not None:
            entry["embedding"] = embeddings[idx]
        entries.append(entry)

    payload = {
        "embedding_model": model_used,
        "documents": entries,
    }
    index_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return index_file


def load_local_kb_documents(
    index_dir: Path | str,
) -> tuple[list[Document], Optional[list[list[float]]]]:
    """Load documents and optional embeddings from local_kb_index.json."""
    index_file = Path(index_dir) / LOCAL_INDEX_FILENAME
    if not index_file.exists():
        return [], None

    try:
        payload = json.loads(index_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [], None

    raw_docs = payload.get("documents", [])
    if not isinstance(raw_docs, list) or not raw_docs:
        return [], None

    docs: list[Document] = []
    embeddings: list[list[float]] = []
    has_all_embeddings = True

    for item in raw_docs:
        if not isinstance(item, dict):
            continue
        content = item.get("page_content", "")
        metadata = item.get("metadata", {})
        docs.append(Document(page_content=content, metadata=metadata))
        emb = item.get("embedding")
        if isinstance(emb, list) and emb:
            embeddings.append(emb)
        else:
            has_all_embeddings = False

    if not docs:
        return [], None

    return docs, (embeddings if has_all_embeddings and len(embeddings) == len(docs) else None)


def search_local_kb(
    query: str,
    index_dir: Path | str,
    k: int = 8,
    fallback_loader: Optional[Callable[[], list[Document]]] = None,
    min_score: float = 0.0,
) -> list[Document]:
    """Search the local KB index using Gemini vector cosine similarity or lexical fallback."""
    docs, embeddings = load_local_kb_documents(index_dir)

    if not docs and fallback_loader is not None:
        docs = fallback_loader()
        embeddings = None

    if not docs:
        return []

    if embeddings is not None and len(embeddings) == len(docs):
        query_embs = _embed_texts_with_gemini([query])
        if query_embs and len(query_embs) == 1:
            q_vec = np.asarray(query_embs[0], dtype=np.float32)
            doc_matrix = np.asarray(embeddings, dtype=np.float32)
            q_norm = np.linalg.norm(q_vec)
            d_norms = np.linalg.norm(doc_matrix, axis=1)
            denom = np.where(d_norms * q_norm == 0, 1.0, d_norms * q_norm)
            sims = (doc_matrix @ q_vec) / denom
            ranked_indices = np.argsort(-sims)[:k]
            return [
                docs[int(i)]
                for i in ranked_indices
                if float(sims[int(i)]) >= min_score
            ]

    scored_pairs = [
        (_lexical_score(query, doc.page_content), doc)
        for doc in docs
    ]
    scored_pairs.sort(key=lambda pair: pair[0], reverse=True)
    if min_score > 0.0:
        scored_pairs = [pair for pair in scored_pairs if pair[0] >= min_score]
    return [doc for _, doc in scored_pairs[:k]]
