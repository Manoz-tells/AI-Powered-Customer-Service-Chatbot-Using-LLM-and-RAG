import argparse
import json
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from llm_config import get_embedding_model
from local_kb_store import build_local_kb_index


PROJECT_ROOT = Path(__file__).resolve().parent.parent
KB_DIR = PROJECT_ROOT / "knowledge_base"
INDEX_DIR = PROJECT_ROOT / "faiss_kb_index"
METADATA_FILE = KB_DIR / "metadata.json"


DEFAULT_METADATA = {
    "version": "1.0",
    "product": "unknown",
    "region": "global",
    "access_level": "public",
    "effective_date": "1900-01-01",
    "expiry_date": "2099-12-31"
}


def load_metadata(kb_dir=None):
    metadata_file = (Path(kb_dir) / "metadata.json") if kb_dir else METADATA_FILE
    if not metadata_file.exists():
        print("[ERROR] metadata.json not found.")
        return {}

    try:
        with open(metadata_file, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception as error:
        print(f"[ERROR] Could not load metadata.json: {error}")
        return {}


def _read_document_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(file_path))
            return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
        except Exception:
            return ""
    return file_path.read_text(encoding="utf-8", errors="ignore").strip()


def load_knowledge_base(kb_dir=None):
    target_kb_dir = Path(kb_dir) if kb_dir else KB_DIR
    metadata_map = load_metadata(target_kb_dir)

    documents = []

    kb_files = sorted(
        p for p in target_kb_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".txt", ".md", ".csv", ".pdf"}
    )

    for file_path in kb_files:
        if file_path.name == "manifest.txt":
            continue
        filename = file_path.name

        try:
            content = _read_document_text(file_path)

            if not content:
                print(f"[SKIP] Empty file: {filename}")
                continue

            metadata = DEFAULT_METADATA.copy()

            if filename in metadata_map:
                metadata.update(metadata_map[filename])
            else:
                print(
                    f"[WARNING] No metadata found for {filename}. "
                    f"Using safe defaults."
                )

            metadata["source"] = filename

            document = Document(
                page_content=content,
                metadata=metadata
            )

            documents.append(document)

            print(
                f"[LOADED] {filename} | "
                f"access={metadata['access_level']} | "
                f"effective={metadata['effective_date']} | "
                f"expiry={metadata['expiry_date']}"
            )

        except Exception as error:
            print(f"[ERROR] Could not process {filename}: {error}")

    return documents


def build_faiss_index(kb_dir=None, index_dir=None):
    target_kb_dir = Path(kb_dir) if kb_dir else KB_DIR
    target_index_dir = Path(index_dir) if index_dir else INDEX_DIR
    documents = load_knowledge_base(target_kb_dir)

    if not documents:
        print("[ERROR] No knowledge-base documents found.")
        return

    local_index_file = build_local_kb_index(documents, target_index_dir)
    print(f"\n[SUCCESS] Local KB index saved: {local_index_file}")

    print(f"\nBuilding FAISS index from {len(documents)} documents...")

    try:
        import faiss  # noqa: F401

        embeddings = HuggingFaceEmbeddings(
            model_name=get_embedding_model()
        )

        vectorstore = FAISS.from_documents(
            documents,
            embeddings
        )

        vectorstore.save_local(str(target_index_dir))

        print("\n[SUCCESS] FAISS knowledge-base index created.")
        print(f"Index location: {target_index_dir}")
    except (ImportError, OSError) as error:
        print(
            f"[INFO] FAISS native library unavailable ({error}); "
            f"built local KB index instead."
        )

    print("\nStored metadata:")

    for document in documents:
        print(document.metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build KB FAISS and Local Index")
    parser.add_argument("--kb-dir", type=str, default=None)
    parser.add_argument("--index-dir", type=str, default=None)
    args = parser.parse_args()
    build_faiss_index(kb_dir=args.kb_dir, index_dir=args.index_dir)
