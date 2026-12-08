import json
import os
from pathlib import Path
import threading
import time
import uuid

from pii_masker import PIIMasker


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class MultimodalQueue:
    """
    Handles multimodal processing that may take longer than
    the 30-second response threshold.
    """

    MAX_SYNC_SECONDS = 30

    def __init__(self, job_store_file=None):
        self.jobs = {}
        self._events = {}
        self._lock = threading.Lock()
        self.pii_masker = PIIMasker()
        self.job_store_file = (
            str(job_store_file)
            if job_store_file is not None
            else str(PROJECT_ROOT / "multimodal_jobs.json")
        )

    def _persist_job_locked(self, job_id):
        """Persist a PII-masked job record while holding self._lock."""
        try:
            if os.path.exists(self.job_store_file):
                with open(self.job_store_file, "r", encoding="utf-8") as file:
                    saved_jobs = json.load(file)
                if not isinstance(saved_jobs, dict):
                    saved_jobs = {}
            else:
                saved_jobs = {}
        except (OSError, json.JSONDecodeError):
            saved_jobs = {}

        masked_record = self.pii_masker.mask_dict(dict(self.jobs[job_id]))
        saved_jobs[job_id] = {
            **saved_jobs.get(job_id, {}),
            **masked_record,
        }

        try:
            parent = Path(self.job_store_file).parent
            parent.mkdir(parents=True, exist_ok=True)
            with open(self.job_store_file, "w", encoding="utf-8") as file:
                json.dump(saved_jobs, file, indent=4)
        except OSError:
            pass

    def _run_job(
        self,
        job_id,
        processor,
        file_path,
        on_complete=None
    ):
        with self._lock:
            self.jobs[job_id]["status"] = "running"
            self.jobs[job_id]["started_at"] = time.time()

        callback_payload = None
        try:
            result = processor.process(file_path)

            with self._lock:
                self.jobs[job_id]["status"] = "completed"
                self.jobs[job_id]["result"] = result
                self.jobs[job_id]["completed_at"] = time.time()
                self._persist_job_locked(job_id)
                if on_complete:
                    callback_payload = dict(self.jobs[job_id])

        except Exception as error:
            with self._lock:
                self.jobs[job_id]["status"] = "failed"
                self.jobs[job_id]["error"] = self.pii_masker.mask(str(error))
                self.jobs[job_id]["completed_at"] = time.time()
                self._persist_job_locked(job_id)
        finally:
            evt = self._events.get(job_id)
            if evt is not None:
                evt.set()

        if callback_payload is not None and on_complete:
            on_complete(callback_payload)

    def submit(
        self,
        processor,
        file_path,
        on_complete=None,
        metadata=None,
        session_id="default"
    ):
        job_id = str(uuid.uuid4())
        done_event = threading.Event()

        job_record = {
            "job_id": job_id,
            "session_id": session_id,
            "file_path": str(file_path),
            "status": "queued",
            "result": None
        }
        if metadata:
            job_record.update(metadata)

        with self._lock:
            self._events[job_id] = done_event
            self.jobs[job_id] = job_record
            self._persist_job_locked(job_id)

        worker = threading.Thread(
            target=self._run_job,
            args=(job_id, processor, file_path, on_complete),
            daemon=True
        )
        worker.start()

        return {
            "queued": True,
            "job_id": job_id,
            "session_id": session_id,
            "status": "queued",
            "message": "File processing started in the background."
        }

    def process_with_timeout(
        self,
        processor,
        file_path,
        timeout_seconds=None,
        metadata=None,
        session_id="default",
        on_complete=None
    ):
        """
        Run processing synchronously up to `timeout_seconds` (default 30s).
        If processing exceeds the threshold, return immediately with a
        background-queue notification.
        """
        threshold = (
            self.MAX_SYNC_SECONDS
            if timeout_seconds is None
            else timeout_seconds
        )
        submission = self.submit(
            processor=processor,
            file_path=file_path,
            on_complete=on_complete,
            metadata=metadata,
            session_id=session_id,
        )
        job_id = submission["job_id"]
        done_event = self._events.get(job_id)

        if done_event is not None and done_event.wait(timeout=threshold):
            status = self.get_status(job_id)
            return {
                "queued": False,
                "timed_out": False,
                "job_id": job_id,
                "session_id": session_id,
                "status": status.get("status"),
                "result": status.get("result"),
                "error": status.get("error"),
                "message": "File processed within synchronous threshold."
            }

        return {
            "queued": True,
            "timed_out": True,
            "job_id": job_id,
            "session_id": session_id,
            "status": self.get_status(job_id).get("status", "running"),
            "result": None,
            "message": (
                f"Processing exceeded {threshold} seconds and was moved to "
                f"the background queue. You will be notified once complete."
            )
        }

    def get_status(self, job_id):
        with self._lock:
            job = self.jobs.get(job_id)

            if not job:
                return {
                    "found": False,
                    "job_id": job_id,
                    "status": "NOT_FOUND"
                }

            return {
                "found": True,
                "job_id": job_id,
                "session_id": job.get("session_id", "default"),
                "status": job.get("status"),
                "result": job.get("result"),
                "error": job.get("error"),
                "file_name": job.get("file_name"),
                "file_path": job.get("file_path"),
                "upload_key": job.get("upload_key")
            }

    def get_session_jobs(self, session_id):
        with self._lock:
            return [
                dict(job)
                for job in self.jobs.values()
                if job.get("session_id", "default") == session_id
            ]

    def restore_job(self, job):
        job_id = job.get("job_id")

        if not job_id:
            return

        with self._lock:
            if job_id in self.jobs:
                return

            restored = {
                "job_id": job_id,
                "session_id": job.get("session_id", "default"),
                "file_path": job.get("file_path"),
                "status": job.get("status", "completed"),
                "result": job.get("result"),
                "error": job.get("error")
            }
            for extra_key in ("file_name", "upload_key", "started_at", "completed_at"):
                if extra_key in job:
                    restored[extra_key] = job[extra_key]

            self.jobs[job_id] = restored
