from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import time as time_module
import uuid

import streamlit as st

from escalation_engine import EscalationEngine
from evidence_comparator import EvidenceComparator
from evidence_quality import EvidenceQualityChecker
from file_retention import FileRetentionManager
from kb_faiss_builder import build_faiss_index
from kb_production_controller import KBProductionController
from kb_update_pipeline import KnowledgeBaseUpdatePipeline
from langchain_helper import safe_kb_query
from language_manager import LanguageManager
from multimodal_processor import MultimodalProcessor
from multimodal_queue import MultimodalQueue
from multimodal_safety import MultimodalSafetyGuard
from pii_masker import PIIMasker
from sentiment_analyzer import SentimentAnalyzer
from session_manager import SessionManager
from ticket_workflow import TicketWorkflow
from tone_adjuster import ToneAdjuster


PROJECT_ROOT = Path(__file__).resolve().parent.parent
JOB_STORE_FILE = PROJECT_ROOT / "multimodal_jobs.json"
UPLOAD_DIR = PROJECT_ROOT / ".uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Service Chatbot",
    page_icon="🤖"
)

st.title("CUSTOMER SERVICE CHATBOT 🤖")


# ============================================================
# LOAD COMPONENTS
# ============================================================

@st.cache_resource
def load_components():
    kb_controller = KBProductionController()
    return (
        SentimentAnalyzer(),
        EscalationEngine(),
        ToneAdjuster(),
        TicketWorkflow(),
        MultimodalProcessor(),
        PIIMasker(),
        EvidenceComparator(),
        EvidenceQualityChecker(),
        MultimodalSafetyGuard(),
        MultimodalQueue(job_store_file=JOB_STORE_FILE),
        FileRetentionManager(),
        LanguageManager(),
        SessionManager(),
        kb_controller,
        KnowledgeBaseUpdatePipeline(controller=kb_controller),
    )


(
    sentiment_analyzer,
    escalation_engine,
    tone_adjuster,
    ticket_workflow,
    multimodal_processor,
    pii_masker,
    evidence_comparator,
    evidence_quality_checker,
    multimodal_safety_guard,
    multimodal_queue,
    file_retention_manager,
    language_manager,
    session_manager,
    kb_controller,
    kb_pipeline,
) = load_components()


# ============================================================
# SESSION STATE (ISOLATED PER CUSTOMER SESSION)
# ============================================================

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []

if "conversation_start" not in st.session_state:
    st.session_state.conversation_start = datetime.now()

if "existing_tickets" not in st.session_state:
    st.session_state.existing_tickets = []

if "ticket_counter" not in st.session_state:
    st.session_state.ticket_counter = 1

if "multimodal_jobs" not in st.session_state:
    try:
        with open(JOB_STORE_FILE, "r", encoding="utf-8") as file:
            loaded_jobs = json.load(file)
            all_jobs = loaded_jobs if isinstance(loaded_jobs, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        all_jobs = {}

    st.session_state.multimodal_jobs = {
        jid: job
        for jid, job in all_jobs.items()
        if job.get("session_id") == st.session_state.session_id
    }
    for saved_job in st.session_state.multimodal_jobs.values():
        multimodal_queue.restore_job(saved_job)

if "multimodal_upload_map" not in st.session_state:
    st.session_state.multimodal_upload_map = {
        job["upload_key"]: job["job_id"]
        for job in st.session_state.multimodal_jobs.values()
        if job.get("upload_key") and job.get("job_id")
    }


# ============================================================
# SIDEBAR: SESSION, ACCESS ROLE & PRODUCTION KB PIPELINE
# ============================================================

with st.sidebar:
    st.header("Session & Controls")
    customer_id = st.text_input("Session / Customer ID:", value=st.session_state.session_id)
    if customer_id.strip() and customer_id.strip() != st.session_state.session_id:
        st.session_state.session_id = customer_id.strip()
        session_state = session_manager.start_or_resume_session(st.session_state.session_id)
        st.session_state.conversation_history = session_state.get("history", [])
        if session_state.get("restored_summary"):
            st.info("Restored summary from previous session (within 24h): " + session_state["restored_summary"])

    user_role = st.selectbox("Access Role", options=["public", "agent", "manager", "admin"], index=0)

    if st.button("Start New Session"):
        session_manager.end_session(st.session_state.session_id)
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.conversation_history = []
        st.session_state.conversation_start = datetime.now()
        st.session_state.multimodal_jobs = {}
        st.session_state.multimodal_upload_map = {}
        st.success("Started isolated new session.")

    st.divider()
    st.subheader("KB Production Pipeline")
    enforce_mw = st.checkbox("Enforce Maintenance Window", value=False)
    if st.button("Run KB Update Pipeline"):
        pipeline_res = kb_pipeline.run(
            actor_role=user_role,
            enforce_maintenance_window=enforce_mw,
        )
        if pipeline_res.get("success"):
            st.success("KB pipeline completed.")
        else:
            st.warning(pipeline_res.get("message") or pipeline_res.get("error", "KB update blocked."))
        st.json(pipeline_res)

    st.caption("Monitoring Summary")
    st.json(kb_controller.get_monitoring_summary())


# ============================================================
# KNOWLEDGE BASE CREATION
# ============================================================

if st.button("Create Knowledgebase"):
    auth = kb_controller.authorize_access(user_role, required_role="admin")
    if not auth["authorized"]:
        st.error(f"Unauthorized: role '{user_role}' cannot rebuild the knowledge base.")
    else:
        with st.spinner("Creating knowledgebase..."):
            try:
                build_faiss_index()
                st.success("Knowledgebase created successfully.")
            except Exception as error:
                st.error(f"Failed to create knowledgebase: {error}")


# ============================================================
# USER QUESTION & MULTIMODAL UPLOAD
# ============================================================

question = st.text_input("Question:")

uploaded_file = st.file_uploader(
    "Upload an image, PDF, or text file:",
    key="multimodal_file_uploader",
    type=["png", "jpg", "jpeg", "webp", "pdf", "txt"]
)


# ============================================================
# R5: MULTIMODAL FILE PROCESSING (30s SYNC -> ASYNC QUEUE)
# ============================================================

uploaded_evidence = None
uploaded_text = ""

if uploaded_file:
    file_bytes = uploaded_file.getvalue()
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(uploaded_file.name).name)
    session_prefix = re.sub(r"[^A-Za-z0-9_-]", "_", st.session_state.session_id)
    temp_file_path = str(UPLOAD_DIR / f".r5_{session_prefix}_{safe_name}")

    with open(temp_file_path, "wb") as file:
        file.write(file_bytes)

    validation_result = multimodal_processor.validate_file(temp_file_path)

    if not validation_result.get("valid", False):
        file_retention_manager.delete_file(temp_file_path)
        st.error(validation_result.get("reason", "Invalid file."))

    else:
        safety_result = multimodal_safety_guard.validate(uploaded_file.name)
        if not safety_result.get("safe", False):
            file_retention_manager.delete_file(temp_file_path)
            st.error("File rejected for security reasons.")

        else:
            upload_key = hashlib.sha256(
                f"{st.session_state.session_id}:".encode("utf-8") + file_bytes
            ).hexdigest()

            if upload_key not in st.session_state.multimodal_upload_map:
                job_result = multimodal_queue.process_with_timeout(
                    processor=multimodal_processor,
                    file_path=temp_file_path,
                    timeout_seconds=MultimodalQueue.MAX_SYNC_SECONDS,
                    metadata={
                        "file_name": uploaded_file.name,
                        "upload_key": upload_key,
                    },
                    session_id=st.session_state.session_id,
                )
                job_id = job_result.get("job_id")
                st.session_state.multimodal_jobs[job_id] = {
                    "job_id": job_id,
                    "session_id": st.session_state.session_id,
                    "file_name": uploaded_file.name,
                    "file_path": temp_file_path,
                    "upload_key": upload_key,
                }
                st.session_state.multimodal_upload_map[upload_key] = job_id

                if job_result.get("timed_out"):
                    st.info(job_result.get("message"))
            else:
                job_id = st.session_state.multimodal_upload_map[upload_key]

            job_status = multimodal_queue.get_status(job_id)
            current_status = job_status.get("status", "unknown")

            if current_status in ("queued", "running", "processing"):
                st.info("File is being processed in the background. You will be notified once complete.")

            elif current_status == "completed":
                uploaded_evidence = job_status.get("result")

                if uploaded_evidence:
                    uploaded_text = uploaded_evidence.get("text", "")
                    content_safety_result = multimodal_safety_guard.validate(uploaded_text)

                    if not content_safety_result.get("safe", False):
                        file_retention_manager.delete_file(temp_file_path)
                        st.error("File content rejected for security reasons.")
                        uploaded_evidence = None
                        uploaded_text = ""

                    else:
                        quality_result = evidence_quality_checker.check(
                            uploaded_text,
                            uploaded_evidence.get("evidence", {}),
                            file_path=temp_file_path,
                        )

                        if quality_result.get("quality") == "LOW":
                            st.warning(
                                "The uploaded file has low-quality or insufficient evidence "
                                f"({quality_result.get('reason')}). Please upload a clearer file."
                            )
                        else:
                            st.success("File processed successfully.")
                            st.write("**Extracted Evidence:**")
                            st.json(pii_masker.mask_dict(uploaded_evidence.get("evidence", {})))

                            if question:
                                evidence_result = evidence_comparator.compare(
                                    question,
                                    uploaded_evidence.get("evidence", {})
                                )
                                st.write("**Evidence Verification:**")
                                st.json(pii_masker.mask_dict(evidence_result))

                                if evidence_result.get("status") == "CONFLICT_DETECTED":
                                    st.error(
                                        "The uploaded evidence conflicts with the customer message. "
                                        "Please verify the information."
                                    )
                                elif evidence_result.get("status") == "CLARIFICATION_REQUIRED":
                                    st.warning(
                                        "Some required evidence could not be verified. "
                                        "Please provide clearer or more complete information."
                                    )

            elif current_status == "failed":
                st.error("Background processing failed: " + str(job_status.get("error", "Unknown error")))
            else:
                st.warning("Background job status: " + str(current_status))


# ============================================================
# R5: FILE RETENTION CLEANUP
# ============================================================

file_retention_manager.cleanup_directory(UPLOAD_DIR)


# ============================================================
# R5: BACKGROUND JOB STATUS (SESSION-ISOLATED & SAFETY-GATED)
# ============================================================

if st.session_state.multimodal_jobs:
    st.subheader("Background File Processing")

    for job_id, job_info in st.session_state.multimodal_jobs.items():
        job_status = multimodal_queue.get_status(job_id)
        if job_status.get("session_id") != st.session_state.session_id:
            continue

        st.write(f"**Job:** `{job_id}`")
        st.write(f"**File:** {job_info.get('file_name', 'Unknown')}")
        st.write(f"**Status:** {job_status.get('status', 'Unknown')}")

        if job_status.get("status") == "failed":
            st.error("Background processing failed: " + str(job_status.get("error", "Unknown error")))
        elif job_status.get("status") in ("running", "processing"):
            st.info("Processing file in background...")
        elif job_status.get("status") == "queued":
            st.info("File is waiting in the processing queue...")
        elif job_status.get("status") == "completed":
            result = job_status.get("result") or {}
            text_guard = multimodal_safety_guard.validate(result.get("text", ""))
            if not text_guard.get("safe", False):
                st.error("Job output hidden: prompt injection detected in file content.")
            else:
                st.success("Background processing completed.")
                if result:
                    st.write("**Extracted Evidence:**")
                    st.json(pii_masker.mask_dict(result.get("evidence", {})))


# ============================================================
# PROCESS QUESTION
# ============================================================

if question:
    turn_start = time_module.perf_counter()
    now_time = datetime.now()

    session_state = session_manager.start_or_resume_session(
        session_id=st.session_state.session_id,
        current_time=now_time,
    )
    if session_state.get("expired"):
        if session_state.get("restored_summary"):
            st.info("Session expired after 30 min inactivity; restored summary (within 24h): " + session_state["summary"])
        else:
            st.info("Previous session expired over 24 hours ago; started a new session.")
        st.session_state.conversation_history = []
        st.session_state.conversation_start = now_time

    # R6: Language, Entity & Clarification Analysis
    lang_result = language_manager.process_message(question)
    effective_question = lang_result.get("normalized_message") or question

    if lang_result.get("needs_clarification"):
        st.warning(lang_result.get("clarification_message"))

    # R1: Sentiment Analysis
    sentiment_result = sentiment_analyzer.analyze(
        message=effective_question,
        conversation_history=st.session_state.conversation_history,
    )
    sentiment = sentiment_result.get("sentiment", "neutral")
    confidence = sentiment_result.get("confidence", 0.0)

    # R1: Escalation Detection
    escalation_result = escalation_engine.evaluate(
        message=effective_question,
        sentiment=sentiment,
        confidence=confidence,
        conversation_start=st.session_state.conversation_start,
        current_time=now_time,
        conversation_history=st.session_state.conversation_history,
    )

    # R4: Grounded Knowledge Base RAG (History + Role + Language + Evidence)
    kb_response = safe_kb_query(
        query=effective_question,
        required_access_level=user_role,
        conversation_history=st.session_state.conversation_history,
        response_language=lang_result.get("language"),
        uploaded_evidence=uploaded_evidence,
    )

    original_answer = kb_response.get(
        "result",
        "I don't know based on the available knowledge base."
    )

    # R1: Tone Adjustment
    try:
        adjusted_answer = tone_adjuster.adjust(
            response=original_answer,
            sentiment=sentiment,
            confidence=confidence,
        )
    except Exception as error:
        error_text = str(error).lower()
        adjusted_answer = original_answer
        if "429" in error_text or "resource_exhausted" in error_text or "quota" in error_text:
            st.warning("The Gemini API request limit was reached. Showing knowledge-base response without tone adjustment.")
        elif "503" in error_text or "unavailable" in error_text:
            st.warning("The Gemini service is temporarily unavailable. Showing knowledge-base response without tone adjustment.")
        else:
            st.warning("Tone adjustment is temporarily unavailable. Showing original knowledge-base response.")

    # R1: Escalation Record
    escalation_record = None
    if escalation_result.get("escalate", False):
        escalation_record = escalation_engine.create_escalation_record(
            escalation_result=escalation_result,
            conversation_history=st.session_state.conversation_history,
            current_message=question,
        )

    # Display Answer & Citations
    st.header("Answer")
    st.write(adjusted_answer)

    source_citations = kb_response.get("source_citations", [])
    if source_citations:
        st.subheader("Knowledge Base Sources")
        for citation in source_citations:
            st.write(
                f"- `{citation.get('source', 'Unknown')}` "
                f"(v{citation.get('version', 'Unknown')}, access={citation.get('access_level', 'public')})"
            )

    blocked_sources = kb_response.get("blocked_sources", [])
    if blocked_sources:
        st.warning("Unsafe knowledge-base content was blocked: " + ", ".join(blocked_sources))

    grounding_info = kb_response.get("grounding", {})
    if grounding_info and not grounding_info.get("grounded", True):
        st.warning("Potential unsupported claims detected: " + ", ".join(grounding_info.get("unsupported_claims", [])))

    service_error = kb_response.get("error")
    if service_error == "RATE_LIMIT":
        st.warning("The Gemini API request limit was reached. Using knowledge-base fallback.")
    elif service_error == "SERVICE_UNAVAILABLE":
        st.warning("The Gemini service is temporarily unavailable. Using knowledge-base fallback.")
    elif service_error == "MISSING_API_KEY":
        st.info("Gemini API key is not configured. Showing direct knowledge-base fallback results.")

    # Conversation & Language Diagnostics
    st.subheader("Conversation & Language Analysis")
    st.write(f"**Language:** {lang_result.get('language_name')} (`{lang_result.get('language')}`, conf {lang_result.get('confidence'):.2f})")
    st.write(f"**Sentiment:** {sentiment.capitalize()} (conf {confidence:.2f})")
    if lang_result.get("identifiers"):
        st.write("**Preserved Identifiers:** " + ", ".join(lang_result["identifiers"]))

    if escalation_result.get("escalate", False):
        st.warning("Escalation triggered → " + escalation_result.get("queue", "priority-escalation"))
        reasons = escalation_result.get("reasons", [])
        if reasons:
            st.write("**Escalation reason:** " + ", ".join(reasons))
        if escalation_record and escalation_record.get("record"):
            st.json(escalation_record["record"])
    elif escalation_result.get("queue") == "next-working-day":
        st.info(
            "Outside business hours: normal complaint scheduled for next working day ("
            + str(escalation_result.get("scheduled_for"))
            + ")."
        )

    # R2: Support Ticket (Triggered on Escalation OR Unresolved Query)
    unresolved_kb = "i don't know based on the available knowledge base" in original_answer.lower()
    if escalation_result.get("escalate", False) or unresolved_kb:
        st.subheader("Support Ticket")

        agents = [
            {"name": "Agent A", "skills": ["payment", "refund"], "available": True, "workload": 5},
            {"name": "Agent B", "skills": ["payment", "technical", "general"], "available": True, "workload": 2},
            {"name": "Agent C", "skills": ["security", "legal", "escalation"], "available": True, "workload": 1},
            {"name": "Agent D", "skills": ["technical"], "available": False, "workload": 0},
        ]

        conditions = set(escalation_result.get("conditions", []))
        if "account_compromise" in conditions:
            ticket_severity = "critical"
            ticket_issue_type = "security"
        elif "legal_threat" in conditions:
            ticket_severity = "critical"
            ticket_issue_type = "legal"
        elif "duplicate_payment" in conditions:
            ticket_severity = "high"
            ticket_issue_type = "payment"
        else:
            ticket_severity = "high" if sentiment == "urgent" else "medium"
            ticket_issue_type = "payment" if "payment" in effective_question.lower() else "general"

        ticket_result = ticket_workflow.process(
            message=question,
            existing_tickets=st.session_state.existing_tickets,
            conversation_history=st.session_state.conversation_history,
            start_time=st.session_state.conversation_start,
            current_time=now_time,
            severity=ticket_severity,
            sentiment=sentiment,
            customer_impact="high" if escalation_result.get("escalate") else "medium",
            issue_type=ticket_issue_type,
            agents=agents,
            uploaded_evidence=uploaded_evidence,
        )

        if ticket_result.get("status") == "needs_information":
            validation = ticket_result.get("validation", {})
            st.info(validation.get("clarification_message", "Please provide the required information."))
        else:
            ticket = ticket_result.get("ticket", {})
            duplicate_result = ticket_result.get("duplicate", {})
            related_result = ticket_result.get("related", {})

            if duplicate_result.get("is_duplicate", False):
                st.warning("Duplicate ticket detected; linked to existing ticket instead of creating a duplicate.")
            else:
                ticket_id = "TICKET-" + str(st.session_state.ticket_counter).zfill(3)
                ticket["ticket_id"] = ticket_id
                st.session_state.ticket_counter += 1
                st.session_state.existing_tickets.append(ticket)
                st.write(f"**Ticket ID:** {ticket_id}")

            priority = ticket_result.get("priority", {}).get("priority", "high")
            sla_result = ticket_result.get("sla", {})
            routing = ticket_result.get("routing", {})

            st.write(f"**Priority:** {priority.upper()}")
            st.write(f"**SLA Status:** {sla_result.get('status', 'Unknown')}")

            if related_result.get("is_related"):
                st.info(f"Grouped with related issues under `{related_result.get('group_id')}`.")

            if routing.get("assigned", False):
                st.write(f"**Assigned Agent:** {routing.get('agent', 'Unknown')}")
            else:
                st.warning(f"Ticket routing: {routing.get('reason', 'No agent assigned')} (Queue: {routing.get('queue')})")

            st.subheader("Agent Handoff Summary")
            st.json(ticket_result.get("handoff", {}))

            if sla_result.get("warning", False):
                st.warning("SLA warning: ticket has reached 75% of its SLA.")
            if sla_result.get("breached", False):
                st.error("SLA breached: ticket automatically escalated to " + str(ticket.get("escalation_queue")))

    # Record turn in isolated session manager (retaining >= 10 messages) & log monitoring metrics
    updated_history = session_manager.record_turn(
        session_id=st.session_state.session_id,
        user_message=question,
        assistant_message=adjusted_answer,
        current_time=now_time,
    )
    st.session_state.conversation_history = updated_history

    kb_controller.log_monitoring_event(
        operation="chat_turn",
        success=not bool(service_error and service_error not in ("MISSING_API_KEY", "RATE_LIMIT", "SERVICE_UNAVAILABLE")),
        latency_seconds=time_module.perf_counter() - turn_start,
        confidence=confidence,
        escalations=1 if escalation_result.get("escalate") else 0,
        error=service_error,
    )
