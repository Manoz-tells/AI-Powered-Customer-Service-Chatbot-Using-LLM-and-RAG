# AI-Powered Customer Service Chatbot Using LLM and RAG

A Streamlit-based customer service assistant powered by **LangChain**, **FAISS**, **HuggingFace Instructor Embeddings**, and **Google Gemini** (`gemini-3.5-flash-lite` by default).

## Key Features
- **Grounded Knowledge Base RAG (`src/langchain_helper.py`, `src/kb_faiss_builder.py`, `src/kb_update_pipeline.py`)**:
  - Retrieves active, access-level-checked (`public` / `admin`) and date-valid (`effective_date` / `expiry_date`) documents from `faiss_kb_index/`.
  - Scans retrieved context with `PromptInjectionGuard` before sending it to the LLM.
  - Supports automatic versioning, quarantine of invalid or injected documents, and rollback via `kb_update_pipeline.py`.
- **Sentiment Analysis, Tone Adjustment & Escalation (`src/sentiment_analyzer.py`, `src/tone_adjuster.py`, `src/escalation_engine.py`)**:
  - Classifies customer sentiment (`positive`, `neutral`, `negative`, `frustrated`, `urgent`, `sarcastic`) with deterministic offline fallback when the API key or quota is unavailable.
  - Adjusts response tone safely without altering policy facts.
  - Detects account compromise, duplicate payments, legal threats, after-hours urgent issues, and SLA timeouts.
- **Automated Support Ticketing & SLA Workflow (`src/ticket_workflow.py`)**:
  - Extracts structured ticket fields, validates required fields, calculates priority & business-hour SLA status, detects duplicates/related tickets, routes to available agents by skill & workload, and masks PII for handoff (`src/ticket_handoff.py`, `src/pii_masker.py`).
- **Multimodal Evidence Upload & Verification (`src/multimodal_processor.py`, `src/multimodal_queue.py`, `src/evidence_comparator.py`)**:
  - Supports `.png`, `.jpg`, `.jpeg`, `.webp`, `.pdf` (`pypdf`), and `.txt` uploads in a background queue, checks quality, scans for prompt injection, masks PII, and verifies evidence against customer claims.

## Project Structure
- `src/main.py`: Main Streamlit web application.
- `src/llm_config.py`: Centralized Gemini & embedding configuration (`GEMINI_API_KEY` / `GOOGLE_API_KEY`, `GEMINI_MODEL`, `EMBEDDING_MODEL`).
- `src/langchain_helper.py`: Lazy FAISS + Gemini RAG helpers and fallback logic.
- `src/kb_faiss_builder.py`: Builds `faiss_kb_index/` from `knowledge_base/` and `knowledge_base/metadata.json`.
- `src/kb_update_pipeline.py`: KB validation, prompt-injection quarantine, snapshotting, manifest tracking, and rollback CLI.
- `tests/`: Automated `pytest` suite covering security, sentiment/escalation, ticketing, multimodal processing, and RAG/KB pipelines.

## Setup
1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables (copy `.env.example` to `.env`):
   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   EMBEDDING_MODEL=hkunlp/instructor-large
   ```
   *(Both `GEMINI_API_KEY` and `GOOGLE_API_KEY` are supported. Without an API key, the app runs in deterministic/KB fallback mode.)*

## Usage
- **Rebuild the KB FAISS index** (optional, prebuilt index exists in `faiss_kb_index/`):
  ```bash
  python src/kb_faiss_builder.py
  ```
- **Run the Streamlit app**:
  ```bash
  streamlit run src/main.py
  ```

## Running Tests
```bash
pytest -v
```
