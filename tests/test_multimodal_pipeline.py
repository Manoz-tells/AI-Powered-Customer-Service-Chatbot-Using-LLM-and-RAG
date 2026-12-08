import json
import os
from pathlib import Path
import time

from evidence_comparator import EvidenceComparator
from evidence_quality import EvidenceQualityChecker
from file_retention import FileRetentionManager
from multimodal_processor import MultimodalProcessor
from multimodal_queue import MultimodalQueue


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_multimodal_processor_real_pdf_and_txt_and_validation(tmp_path):
    processor = MultimodalProcessor()

    pdf_path = PROJECT_ROOT / "test_data" / "test1.pdf"
    pdf_result = processor.process(str(pdf_path))
    assert pdf_result["success"] is True
    assert pdf_result["file_type"] == "pdf"
    assert pdf_result["evidence"]["order_ids"] == ["ORD-12345"]
    assert pdf_result["evidence"]["dates"] == ["05/10/2026"]
    assert pdf_result["evidence"]["amounts"] == ["Rs 1499"]
    assert pdf_result["evidence"]["product_names"] == ["Wireless Earbuds"]
    assert pdf_result["evidence"]["error_codes"] == ["ERR-402"]

    txt_file = tmp_path / "receipt.txt"
    txt_file.write_text(
        "Order ID: ORD-99887\nAmount: Rs 500\nProduct: USB Cable",
        encoding="utf-8",
    )
    txt_result = processor.process(str(txt_file))
    assert txt_result["success"] is True
    assert txt_result["evidence"]["order_ids"] == ["ORD-99887"]

    bad_ext = tmp_path / "malware.exe"
    bad_ext.write_bytes(b"MZ")
    assert processor.validate_file(str(bad_ext))["reason"] == "UNSUPPORTED_FILE_TYPE"

    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("", encoding="utf-8")
    assert processor.validate_file(str(empty_txt))["reason"] == "EMPTY_FILE"


def test_evidence_quality_and_comparator():
    checker = EvidenceQualityChecker()
    assert checker.check("short", {})["quality"] == "LOW"
    assert checker.check("This text is definitely long enough", {"order_ids": []})["quality"] == "LOW"
    good = checker.check(
        "Order ID: ORD-12345 Amount: Rs 1499",
        {"order_ids": ["ORD-12345"], "amounts": ["Rs 1499"]},
    )
    assert good["quality"] == "GOOD"
    assert good["usable"] is True

    comparator = EvidenceComparator()
    evidence = {
        "order_ids": ["ORD-12345"],
        "dates": ["05/10/2026"],
        "amounts": ["Rs 1499"],
        "product_names": ["Wireless Earbuds"],
        "error_codes": ["ERR-402"],
    }

    matched = comparator.compare("Order ORD-12345 was charged Rs 1499", evidence)
    assert matched["status"] == "EVIDENCE_MATCHED"

    conflict = comparator.compare("Order ORD-99999 was charged Rs 2000", evidence)
    assert conflict["status"] == "CONFLICT_DETECTED"

    clarify = comparator.compare("Please help with my refund", evidence)
    assert clarify["status"] == "CLARIFICATION_REQUIRED"


def test_file_retention_manager(tmp_path):
    file_path = tmp_path / "old_upload.txt"
    file_path.write_text("temporary upload", encoding="utf-8")

    # Set mtime 120s in the past
    old_time = time.time() - 120
    os.utime(file_path, (old_time, old_time))

    manager = FileRetentionManager(retention_seconds=60)
    assert manager.is_expired(str(file_path)) is True
    res = manager.cleanup_file(str(file_path))
    assert res["deleted"] is True
    assert not file_path.exists()


def test_multimodal_queue_execution_persistence_and_restore(tmp_path):
    store_file = tmp_path / "jobs.json"
    queue = MultimodalQueue(job_store_file=store_file)
    processor = MultimodalProcessor()

    pdf_path = PROJECT_ROOT / "test_data" / "test1.pdf"
    submission = queue.submit(
        processor,
        str(pdf_path),
        metadata={"file_name": "test1.pdf", "upload_key": "abc123"},
    )
    job_id = submission["job_id"]

    deadline = time.time() + 5.0
    status = queue.get_status(job_id)
    while status["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.05)
        status = queue.get_status(job_id)

    assert status["status"] == "completed"
    assert status["result"]["evidence"]["order_ids"] == ["ORD-12345"]
    assert status["file_name"] == "test1.pdf"
    assert status["upload_key"] == "abc123"

    # Persisted cleanly to JSON
    persisted = json.loads(store_file.read_text(encoding="utf-8"))
    assert job_id in persisted
    assert persisted[job_id]["status"] == "completed"

    # restore_job must not overwrite an existing in-memory completed job
    queue.restore_job({"job_id": job_id, "status": "queued", "result": None})
    assert queue.get_status(job_id)["status"] == "completed"


def test_multimodal_currency_normalization_date_conflict_and_timeout_masking(tmp_path):
    comparator = EvidenceComparator()
    evidence = {
        "order_ids": ["ORD-12345"],
        "dates": ["05/10/2026"],
        "amounts": ["₹1499"],
        "product_names": ["Wireless Earbuds"],
        "error_codes": ["ERR-402"],
    }
    # Equivalent currency formatting must MATCH, not conflict
    matched = comparator.compare("Order ORD-12345 paid Rs. 1499.00 on 05/10/2026 ERR-402", evidence)
    assert matched["status"] == "EVIDENCE_MATCHED"

    # Mismatched date and error code must detect conflict
    date_conflict = comparator.compare("Order ORD-12345 on 01/01/2026 had ERR-999", evidence)
    assert date_conflict["status"] == "CONFLICT_DETECTED"

    # Slow processor triggers 30s (configurable) timeout -> queued, and PII is masked on disk
    store_file = tmp_path / "jobs_masked.json"
    queue = MultimodalQueue(job_store_file=store_file)

    class SlowProcessor:
        def process(self, fp):
            time.sleep(0.25)
            return {"success": True, "text": "Contact bob@example.com", "evidence": {"order_ids": ["ORD-1"]}}

    res = queue.process_with_timeout(SlowProcessor(), str(tmp_path / "dummy.txt"), timeout_seconds=0.05, session_id="sess_1")
    assert res["timed_out"] is True
    assert res["queued"] is True

    time.sleep(0.35)
    persisted = json.loads(store_file.read_text(encoding="utf-8"))
    job_payload = persisted[res["job_id"]]
    assert "bob@example.com" not in json.dumps(job_payload)
    assert "[EMAIL_MASKED]" in json.dumps(job_payload)
