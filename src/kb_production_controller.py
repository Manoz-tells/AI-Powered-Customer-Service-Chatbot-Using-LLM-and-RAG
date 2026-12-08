from datetime import datetime, time, timedelta
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from pii_masker import PIIMasker


class KBProductionController:

    def __init__(
        self,
        maintenance_start=time(2, 0),
        maintenance_end=time(4, 0),
        retry_delays=(15, 30, 60),
        health_check_minutes=5,
        scheduled_hour=2,
        scheduled_minute=0,
        log_file: Optional[str] = None
    ):
        self.maintenance_start = maintenance_start
        self.maintenance_end = maintenance_end
        self.retry_delays = tuple(retry_delays)
        self.health_check_minutes = health_check_minutes
        self.scheduled_hour = scheduled_hour
        self.scheduled_minute = scheduled_minute
        self.pii_masker = PIIMasker()

        project_root = Path(__file__).resolve().parent.parent
        self.log_file = Path(log_file) if log_file else (project_root / "monitoring_logs.jsonl")
        self.monitoring_events: List[Dict[str, Any]] = []
        self.failure_count = 0
        self.retry_history: List[Dict[str, Any]] = []
        self.last_activation: Optional[Dict[str, Any]] = None

    # ========================================================
    # SCHEDULE & MAINTENANCE WINDOW
    # ========================================================

    def configure_schedule(
        self,
        scheduled_hour: int,
        scheduled_minute: int = 0,
        maintenance_start: Optional[time] = None,
        maintenance_end: Optional[time] = None
    ) -> Dict[str, Any]:
        self.scheduled_hour = scheduled_hour
        self.scheduled_minute = scheduled_minute
        if maintenance_start is not None:
            self.maintenance_start = maintenance_start
        if maintenance_end is not None:
            self.maintenance_end = maintenance_end
        return {
            "scheduled_hour": self.scheduled_hour,
            "scheduled_minute": self.scheduled_minute,
            "maintenance_start": self.maintenance_start.isoformat(),
            "maintenance_end": self.maintenance_end.isoformat(),
        }

    def should_run_scheduled_update(self, current_time=None) -> bool:
        if current_time is None:
            current_time = datetime.now()
        scheduled = time(self.scheduled_hour, self.scheduled_minute)
        return current_time.time() >= scheduled and self.is_maintenance_window(current_time)

    def is_maintenance_window(self, current_time=None):

        if current_time is None:
            current_time = datetime.now()

        current = current_time.time()

        if self.maintenance_start <= self.maintenance_end:
            return (
                self.maintenance_start
                <= current
                < self.maintenance_end
            )

        return (
            current >= self.maintenance_start
            or current < self.maintenance_end
        )

    # ========================================================
    # RETRY SCHEDULE & EXECUTION STATE (15, 30, 60 min)
    # ========================================================

    def get_retry_schedule(self):

        return [
            {
                "attempt": index + 1,
                "delay_minutes": delay
            }
            for index, delay
            in enumerate(self.retry_delays)
        ]

    def record_failure(self, error_message: str, current_time=None) -> Dict[str, Any]:
        if current_time is None:
            current_time = datetime.now()

        self.failure_count += 1
        attempt_idx = self.failure_count - 1
        if attempt_idx < len(self.retry_delays):
            delay_min = self.retry_delays[attempt_idx]
            next_retry_at = (current_time + timedelta(minutes=delay_min)).isoformat()
            entry = {
                "attempt": self.failure_count,
                "delay_minutes": delay_min,
                "next_retry_at": next_retry_at,
                "error": self.pii_masker.mask(str(error_message)),
                "exhausted": False,
            }
        else:
            entry = {
                "attempt": self.failure_count,
                "delay_minutes": None,
                "next_retry_at": None,
                "error": self.pii_masker.mask(str(error_message)),
                "exhausted": True,
            }

        self.retry_history.append(entry)
        return entry

    def reset_retries(self) -> None:
        self.failure_count = 0
        self.retry_history.clear()

    # ========================================================
    # QUALITY CHECK (Accuracy & Grounding Regression Gate)
    # ========================================================

    def quality_check(
        self,
        previous_documents,
        new_documents,
        baseline_metrics: Optional[Dict[str, float]] = None,
        candidate_metrics: Optional[Dict[str, float]] = None
    ):
        if baseline_metrics and candidate_metrics:
            base_acc = float(baseline_metrics.get("accuracy", 1.0))
            cand_acc = float(candidate_metrics.get("accuracy", 1.0))
            base_ground = float(baseline_metrics.get("grounding", 1.0))
            cand_ground = float(candidate_metrics.get("grounding", 1.0))

            if cand_acc < base_acc:
                return {
                    "passed": False,
                    "reason": f"Update rejected: accuracy dropped from {base_acc:.2f} to {cand_acc:.2f}."
                }
            if cand_ground < base_ground:
                return {
                    "passed": False,
                    "reason": f"Update rejected: grounding dropped from {base_ground:.2f} to {cand_ground:.2f}."
                }

        if not new_documents:
            return {
                "passed": True,
                "reason": "No KB changes detected."
            }

        if not previous_documents:
            return {
                "passed": True,
                "reason": "Initial KB population."
            }

        return {
            "passed": True,
            "reason": "KB quality and grounding regression checks passed."
        }

    # ========================================================
    # GROUNDING CHECK
    # ========================================================

    def grounding_check(
        self,
        documents
    ):

        if not documents:
            return {
                "passed": False,
                "reason": "No documents available for grounding."
            }

        empty_documents = []

        for document in documents:
            path = Path(document)
            if path.exists():
                if path.stat().st_size == 0:
                    empty_documents.append(path.name)

        if empty_documents:
            return {
                "passed": False,
                "reason": "Empty documents detected.",
                "documents": empty_documents
            }

        return {
            "passed": True,
            "reason": "Grounding check passed."
        }

    # ========================================================
    # HEALTH CHECK & 5-MIN POST-ACTIVATION WATCH
    # ========================================================

    def health_check(
        self,
        faiss_result,
        grounding_result
    ):

        faiss_ok = (
            faiss_result is None
            or faiss_result.get("success", False)
        )

        grounding_ok = grounding_result.get(
            "passed",
            False
        )

        healthy = (
            faiss_ok
            and grounding_ok
        )

        return {
            "healthy": healthy,
            "faiss_ok": faiss_ok,
            "grounding_ok": grounding_ok
        }

    def start_activation_watch(self, version_name: str, activated_at=None) -> Dict[str, Any]:
        if activated_at is None:
            activated_at = datetime.now()
        self.last_activation = {
            "version": version_name,
            "activated_at": activated_at,
            "watch_until": activated_at + timedelta(minutes=self.health_check_minutes),
        }
        return self.last_activation

    def evaluate_post_activation_health(
        self,
        health_result: Dict[str, Any],
        rollback_callback,
        current_time=None
    ) -> Dict[str, Any]:
        if current_time is None:
            current_time = datetime.now()

        if not self.last_activation:
            return {"rollback_triggered": False, "reason": "No active deployment under watch."}

        within_window = current_time <= self.last_activation["watch_until"]
        if health_result.get("healthy", False):
            return {
                "rollback_triggered": False,
                "within_watch_window": within_window,
                "reason": "Post-activation health check passed."
            }

        if within_window:
            rollback_res = rollback_callback(self.last_activation["version"])
            return {
                "rollback_triggered": True,
                "within_watch_window": True,
                "reason": f"Health check failed within {self.health_check_minutes} minutes of activation.",
                "version": self.last_activation["version"],
                "rollback_result": rollback_res,
            }

        return {
            "rollback_triggered": False,
            "within_watch_window": False,
            "reason": "Health check failed after watch window expired."
        }

    # ========================================================
    # UPDATE DECISION
    # ========================================================

    def approve_update(
        self,
        quality_result,
        grounding_result
    ):

        return (
            quality_result.get("passed", False)
            and grounding_result.get("passed", False)
        )

    # ========================================================
    # ACCESS CONTROL
    # ========================================================

    def authorize_access(
        self,
        role,
        required_role="admin"
    ):

        allowed_roles = {
            "admin": 3,
            "manager": 2,
            "agent": 1
        }

        user_level = allowed_roles.get(str(role).lower(), 0)
        required_level = allowed_roles.get(
            str(required_role).lower(),
            3
        )

        return {
            "authorized": user_level >= required_level,
            "role": role,
            "required_role": required_role
        }

    # ========================================================
    # AUTOMATIC ROLLBACK
    # ========================================================

    def rollback_if_unhealthy(
        self,
        health_result,
        rollback_callback,
        version_name
    ):

        if health_result.get("healthy", False):
            return {
                "rollback_triggered": False,
                "reason": "Health check passed."
            }

        rollback_result = rollback_callback(
            version_name
        )

        return {
            "rollback_triggered": True,
            "reason": "Health check failed.",
            "version": version_name,
            "rollback_result": rollback_result
        }

    # ========================================================
    # MONITORING EVENT & AGGREGATION (PII MASKED)
    # ========================================================

    def create_monitoring_event(
        self,
        operation,
        success,
        latency_seconds=0.0,
        confidence=None,
        escalations=0,
        error=None
    ):
        masked_error = (
            self.pii_masker.mask(str(error))
            if error is not None
            else None
        )
        return {
            "timestamp": datetime.now().isoformat(),
            "operation": operation,
            "success": success,
            "latency_seconds": round(
                latency_seconds,
                3
            ),
            "confidence": confidence,
            "escalations": escalations,
            "error": masked_error
        }

    def log_monitoring_event(
        self,
        operation: str,
        success: bool,
        latency_seconds: float = 0.0,
        confidence: Optional[float] = None,
        escalations: int = 0,
        error: Optional[str] = None,
        persist: bool = True
    ) -> Dict[str, Any]:
        event = self.create_monitoring_event(
            operation=operation,
            success=success,
            latency_seconds=latency_seconds,
            confidence=confidence,
            escalations=escalations,
            error=error,
        )
        self.monitoring_events.append(event)
        if persist:
            try:
                self.log_file.parent.mkdir(parents=True, exist_ok=True)
                with open(self.log_file, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event, ensure_ascii=False) + "\n")
            except OSError:
                pass
        return event

    def get_monitoring_summary(self) -> Dict[str, Any]:
        total = len(self.monitoring_events)
        if total == 0:
            return {
                "total_events": 0,
                "failures": 0,
                "avg_latency_seconds": 0.0,
                "avg_confidence": None,
                "total_escalations": 0,
            }

        failures = sum(1 for e in self.monitoring_events if not e.get("success", False))
        avg_lat = round(
            sum(float(e.get("latency_seconds", 0.0)) for e in self.monitoring_events) / total,
            3
        )
        conf_vals = [float(e["confidence"]) for e in self.monitoring_events if e.get("confidence") is not None]
        avg_conf = round(sum(conf_vals) / len(conf_vals), 3) if conf_vals else None
        total_esc = sum(int(e.get("escalations", 0)) for e in self.monitoring_events)
        return {
            "total_events": total,
            "failures": failures,
            "avg_latency_seconds": avg_lat,
            "avg_confidence": avg_conf,
            "total_escalations": total_esc,
        }


if __name__ == "__main__":

    controller = KBProductionController()
    print("Maintenance window:", controller.is_maintenance_window())
    print("Retry schedule:", controller.get_retry_schedule())
