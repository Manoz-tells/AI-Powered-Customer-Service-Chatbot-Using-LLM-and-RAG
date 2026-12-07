import json
import os
from pathlib import Path
import threading
import time
import uuid


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class MultimodalQueue:
    """
    Handles multimodal processing that may take longer than
    the 30-second response threshold.
    """

    MAX_SYNC_SECONDS = 30

    def __init__(self, job_store_file=None):
        self.jobs = {}
        self._lock = threading.Lock()
        self.job_store_file = (
            str(job_store_file)
            if job_store_file is not None
            else str(PROJECT_ROOT / "multimodal_jobs.json")
        )

    def _persist_job_locked(self, job_id):
        """Persist the job record while holding self._lock."""
        try:
            if os.path.exists(self.job_store_file):
                with open(
                    self.job_store_file,
                    "r",
                    encoding="utf-8"
                ) as file:
                    saved_jobs = json.load(file)
                if not isinstance(saved_jobs, dict):
                    saved_jobs = {}
            else:
                saved_jobs = {}
        except (OSError, json.JSONDecodeError):
            saved_jobs = {}

        saved_jobs[job_id] = {
            **saved_jobs.get(job_id, {}),
            **dict(self.jobs[job_id])
        }

        try:
            parent = Path(self.job_store_file).parent
            parent.mkdir(parents=True, exist_ok=True)
            with open(
                self.job_store_file,
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(
                    saved_jobs,
                    file,
                    indent=4
                )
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
                self.jobs[job_id]["error"] = str(error)
                self.jobs[job_id]["completed_at"] = time.time()
                self._persist_job_locked(job_id)

        if callback_payload is not None and on_complete:
            on_complete(callback_payload)

    def submit(
        self,
        processor,
        file_path,
        on_complete=None,
        metadata=None
    ):
        job_id = str(uuid.uuid4())

        job_record = {
            "job_id": job_id,
            "file_path": str(file_path),
            "status": "queued",
            "result": None
        }
        if metadata:
            job_record.update(metadata)

        with self._lock:
            self.jobs[job_id] = job_record
            self._persist_job_locked(job_id)

        worker = threading.Thread(
            target=self._run_job,
            args=(
                job_id,
                processor,
                file_path,
                on_complete
            ),
            daemon=True
        )

        worker.start()

        return {
            "queued": True,
            "job_id": job_id,
            "status": "queued",
            "message": (
                "File processing started in the background."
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
                "status": job.get("status"),
                "result": job.get("result"),
                "error": job.get("error"),
                "file_name": job.get("file_name"),
                "file_path": job.get("file_path"),
                "upload_key": job.get("upload_key")
            }

    def restore_job(self, job):
        job_id = job.get("job_id")

        if not job_id:
            return

        with self._lock:
            if job_id in self.jobs:
                return

            restored = {
                "job_id": job_id,
                "file_path": job.get("file_path"),
                "status": job.get("status", "completed"),
                "result": job.get("result"),
                "error": job.get("error")
            }
            for extra_key in ("file_name", "upload_key", "started_at", "completed_at"):
                if extra_key in job:
                    restored[extra_key] = job[extra_key]

            self.jobs[job_id] = restored
