# AI-Powered Customer Service Chatbot Using LLM and RAG

A Streamlit-based customer service assistant powered by **LangChain**, **FAISS**, **HuggingFace Instructor Embeddings**, and **Google Gemini** (`gemini-3.5-flash-lite` by default), extended with six production-ready customer-support modules.

## Key Features
1. **Multilingual Sentiment Analysis, Tone Adjustment & Escalation (`src/sentiment_analyzer.py`, `src/tone_adjuster.py`, `src/escalation_engine.py`)**:
   - Classifies `positive`, `neutral`, `negative`, `frustrated`, `urgent`, and `sarcastic` across the current message and up to 10 history turns with confidence scores and multilingual offline fallback.
   - Adjusts response tone while preserving business policies and customer language.
   - Escalates repeated negative messages, high-risk issues (account compromise, duplicate payment, legal threats), and negative chats unresolved > 15 minutes; routes urgent/high-risk after-hours issues (weekends/holidays-aware) to `on-call` and normal complaints to `next-working-day`.
2. **Automated Support Ticketing & SLA Workflow (`src/ticket_workflow.py`, `src/sla_manager.py`, `src/ticket_router.py`, `src/ticket_handoff.py`)**:
   - Converts escalated and unresolved conversations into structured tickets (`customer`, `order`, `product`, `issue`, `evidence`, `contact_details`) and requests missing mandatory fields.
   - Computes 5-factor priority and working-minute SLA status excluding configured weekends and holidays, warning at 75%, auto-escalating on breach, and supporting runtime SLA updates.
   - Detects duplicates, groups related tickets (`group_id`), separates unrelated issues, routes by agent skill/availability/workload/hours (with overflow fallback), and masks PII in handoffs (`src/pii_masker.py`).
3. **Production KB Update & Monitoring Pipeline (`src/kb_update_pipeline.py`, `src/kb_production_controller.py`, `src/kb_faiss_builder.py`)**:
   - Incremental SHA-256 change tracking, cross-file duplicate quarantine, invalid/corrupt file & prompt-injection quarantine, versioned snapshots (including `metadata.json`), and clean rollback.
   - Enforces role-based access control (`admin`/`manager`/`agent`), pre-activation accuracy & grounding regression checks, maintenance-window scheduling, retry tracking (`15`, `30`, `60` min), 5-minute post-activation health rollback, and PII-masked JSONL monitoring (`monitoring_logs.jsonl`).
4. **Grounded RAG Knowledge Assistant (`src/langchain_helper.py`, `src/local_kb_store.py`, `src/prompt_injection_guard.py`)**:
   - Indexes product docs, FAQs, policies, and troubleshooting guides in `knowledge_base/` with `version`, `policy_group`, `product`, `region`, `access_level`, `effective_date`, and `expiry_date`.
   - Enforces role hierarchy, selects latest applicable policy on conflict, ignores future/expired policies for current queries, parses historical dates, checks unsupported claims, screens indirect prompt injections, and provides source citations.
5. **Multimodal Evidence Upload, OCR & Verification (`src/multimodal_processor.py`, `src/multimodal_queue.py`, `src/evidence_quality.py`, `src/evidence_comparator.py`, `src/file_retention.py`)**:
   - Supports `.png`, `.jpg`, `.jpeg`, `.webp`, `.pdf`, and `.txt` with magic-byte validation, OCR/PDF extraction, blur/resolution quality checks, and 5-field verification (`order_ids`, `dates`, `amounts`, `product_names`, `error_codes`).
   - Runs synchronously up to 30 seconds (`MAX_SYNC_SECONDS`) and offloads slower jobs to the background queue with customer notification, PII-masked persistence, prompt-injection rejection, and automatic retention cleanup.
6. **Multilingual, Context & Isolated Session Management (`src/language_manager.py`, `src/session_manager.py`)**:
   - Supports English, Hindi (Devanagari & Hinglish), Spanish, French, and German, including mixed-language switching, typo normalization, multi-request/correction handling, entity preservation, and low-confidence clarification.
   - Isolates concurrent customer sessions, retains >= 10 messages, expires inactive sessions after 30 minutes, and restores masked summaries within 24 hours.

## Configuration (`.env`)
Copy `.env.example` to `.env` and optionally configure:
```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=hkunlp/instructor-large
SUPPORTED_LANGUAGES=en,hi,es,fr,de
MIN_LANGUAGE_CONFIDENCE=0.60
MIN_INTENT_CONFIDENCE=0.55
MAX_HISTORY_MESSAGES=10
SESSION_INACTIVITY_MINUTES=30
SESSION_SUMMARY_RESTORE_HOURS=24
FILE_RETENTION_SECONDS=86400
```
*(Without an API key, the app runs deterministically using local KB search and offline fallbacks.)*

## Usage & Tests
```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
pip install -r requirements.txt

# 2. Rebuild the KB index (optional; prebuilt index included in faiss_kb_index/)
python src/kb_faiss_builder.py

# 3. Run the Streamlit app
streamlit run src/main.py

# 4. Run the full automated test suite
pytest -v
```
