import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import time as time_module

from kb_production_controller import KBProductionController
from prompt_injection_guard import PromptInjectionGuard


class KnowledgeBaseUpdatePipeline:

    def __init__(self, kb_directory=None, controller=None):

        self.project_root = (
            Path(__file__).resolve().parent.parent
        )

        self.kb_directory = (
            Path(kb_directory)
            if kb_directory is not None
            else self.project_root / "knowledge_base"
        )

        self.quarantine_directory = (
            self.kb_directory / "quarantine"
        )

        self.versions_directory = (
            self.kb_directory / "versions"
        )

        self.manifest_file = (
            self.kb_directory / "manifest.txt"
        )

        self.faiss_builder = (
            self.project_root
            / "src"
            / "kb_faiss_builder.py"
        )

        self.kb_directory.mkdir(parents=True, exist_ok=True)
        self.quarantine_directory.mkdir(parents=True, exist_ok=True)
        self.versions_directory.mkdir(parents=True, exist_ok=True)

        self.injection_guard = PromptInjectionGuard()
        self.controller = controller or KBProductionController()

    # ========================================================
    # FILE HASH
    # ========================================================

    def calculate_hash(self, file_path):

        sha256 = hashlib.sha256()

        with open(file_path, "rb") as file:
            for chunk in iter(lambda: file.read(8192), b""):
                sha256.update(chunk)

        return sha256.hexdigest()

    # ========================================================
    # FILE VALIDATION (Extension + Non-empty + Non-binary text)
    # ========================================================

    def is_valid_file(self, file_path):

        allowed_extensions = {".txt", ".md", ".pdf", ".csv"}

        if not file_path.is_file():
            return False

        suffix = file_path.suffix.lower()
        if suffix not in allowed_extensions:
            return False

        try:
            size = file_path.stat().st_size
            if size == 0:
                return False
            if suffix in {".txt", ".md", ".csv"}:
                with open(file_path, "rb") as fh:
                    sample = fh.read(2048)
                if b"\x00" in sample:
                    return False
        except OSError:
            return False

        return True

    # ========================================================
    # DOCUMENT DISCOVERY
    # ========================================================

    def discover_documents(self):

        documents = []
        skip_files = {
            self.manifest_file.name,
            "metadata.json",
        }

        for file_path in sorted(self.kb_directory.iterdir()):
            if file_path.is_file():
                if file_path.name in skip_files:
                    continue
                documents.append(file_path)

        return documents

    # ========================================================
    # DOCUMENT VALIDATION
    # ========================================================

    def validate_documents(self, documents):

        valid = []
        invalid = []

        for file_path in documents:
            if self.is_valid_file(file_path):
                valid.append(file_path)
            else:
                invalid.append(file_path)

        return valid, invalid

    # ========================================================
    # DUPLICATE DOCUMENT DETECTION (Across Filenames)
    # ========================================================

    def detect_duplicates(self, documents, previous_manifest=None):
        previous_manifest = previous_manifest or {}
        seen_hashes = {}
        unique_documents = []
        duplicate_files = []

        # Seed with unchanged files already in manifest
        for file_path in documents:
            if file_path.name in previous_manifest:
                file_hash = self.calculate_hash(file_path)
                if file_hash == previous_manifest[file_path.name]:
                    seen_hashes.setdefault(file_hash, file_path.name)

        for file_path in documents:
            file_hash = self.calculate_hash(file_path)
            existing_name = seen_hashes.get(file_hash)
            if existing_name is not None and existing_name != file_path.name:
                duplicate_files.append({
                    "file": file_path,
                    "duplicate_of": existing_name,
                    "hash": file_hash,
                })
            else:
                seen_hashes[file_hash] = file_path.name
                unique_documents.append(file_path)

        return unique_documents, duplicate_files

    def quarantine_duplicate_files(self, duplicate_items):
        quarantined = []
        for item in duplicate_items:
            file_path = item["file"]
            destination = self.quarantine_directory / file_path.name
            if destination.exists():
                destination.unlink()
            shutil.move(str(file_path), str(destination))
            quarantined.append({
                "file": file_path.name,
                "duplicate_of": item["duplicate_of"],
                "quarantine_path": str(destination),
            })
        return quarantined

    # ========================================================
    # PROMPT INJECTION SCANNING
    # ========================================================

    def scan_for_prompt_injection(self, documents):

        safe_documents = []
        unsafe_documents = []

        for file_path in documents:
            try:
                with open(
                    file_path,
                    "r",
                    encoding="utf-8",
                    errors="ignore"
                ) as file:
                    content = file.read()

                result = self.injection_guard.scan(content)

                if result["safe"]:
                    safe_documents.append(file_path)
                else:
                    unsafe_documents.append({
                        "file": file_path,
                        "patterns": result["detected_patterns"]
                    })

            except Exception as error:
                unsafe_documents.append({
                    "file": file_path,
                    "patterns": [f"SCAN_ERROR: {error}"]
                })

        return safe_documents, unsafe_documents

    # ========================================================
    # QUARANTINE INVALID & INJECTED FILES
    # ========================================================

    def quarantine_invalid_files(self, invalid_files):

        quarantined = []

        for file_path in invalid_files:
            destination = self.quarantine_directory / file_path.name
            if destination.exists():
                destination.unlink()
            shutil.move(str(file_path), str(destination))
            quarantined.append(destination)

        return quarantined

    def quarantine_injection_files(self, unsafe_documents):

        quarantined = []

        for item in unsafe_documents:
            file_path = item["file"]
            destination = self.quarantine_directory / file_path.name
            if destination.exists():
                destination.unlink()
            shutil.move(str(file_path), str(destination))
            quarantined.append({
                "file": file_path.name,
                "patterns": item["patterns"],
                "quarantine_path": str(destination)
            })

        return quarantined

    # ========================================================
    # LOAD PREVIOUS MANIFEST
    # ========================================================

    def load_previous_manifest(self):

        previous_manifest = {}

        if not self.manifest_file.exists():
            return previous_manifest

        with open(self.manifest_file, "r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("|")
                if len(parts) >= 2:
                    previous_manifest[parts[0]] = parts[1]

        return previous_manifest

    # ========================================================
    # CHANGE DETECTION
    # ========================================================

    def detect_changes(self, documents, previous_manifest):

        new_files = []
        modified_files = []
        unchanged_files = []
        current_filenames = set()

        for file_path in documents:
            filename = file_path.name
            current_filenames.add(filename)
            current_hash = self.calculate_hash(file_path)

            if filename not in previous_manifest:
                new_files.append(filename)
            elif previous_manifest[filename] != current_hash:
                modified_files.append(filename)
            else:
                unchanged_files.append(filename)

        deleted_files = sorted(
            filename
            for filename in previous_manifest
            if filename not in current_filenames
        )

        return new_files, modified_files, unchanged_files, deleted_files

    # ========================================================
    # CREATE VERSION SNAPSHOT (Includes metadata.json)
    # ========================================================

    def create_snapshot(self, documents):

        base_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        snapshot_directory = self.versions_directory / base_timestamp
        snapshot_directory.mkdir(parents=True, exist_ok=True)

        for file_path in documents:
            source = Path(file_path).resolve()
            destination = snapshot_directory / source.name
            shutil.copy2(str(source), str(destination))

        metadata_file = self.kb_directory / "metadata.json"
        if metadata_file.exists():
            shutil.copy2(str(metadata_file), str(snapshot_directory / "metadata.json"))

        return snapshot_directory

    # ========================================================
    # LIST VERSIONS
    # ========================================================

    def list_versions(self):

        versions = [
            directory
            for directory in self.versions_directory.iterdir()
            if directory.is_dir()
        ]
        return sorted(versions, key=lambda path: path.name)

    # ========================================================
    # BUILD MANIFEST
    # ========================================================

    def build_manifest(self, documents):

        lines = []

        for file_path in documents:
            file_hash = self.calculate_hash(file_path)
            modified_time = datetime.fromtimestamp(
                file_path.stat().st_mtime
            ).isoformat()
            lines.append(f"{file_path.name}|{file_hash}|{modified_time}")

        with open(self.manifest_file, "w", encoding="utf-8") as file:
            file.write("\n".join(lines))

    # ========================================================
    # FAISS REBUILD
    # ========================================================

    def rebuild_faiss_index(self):

        if not self.faiss_builder.exists():
            return {
                "success": False,
                "message": "FAISS builder not found.",
                "path": str(self.faiss_builder)
            }

        try:
            result = subprocess.run(
                [
                    sys.executable,
                    str(self.faiss_builder),
                    "--kb-dir",
                    str(self.kb_directory),
                ],
                cwd=str(self.project_root),
                capture_output=True,
                text=True
            )

            if result.returncode == 0:
                return {
                    "success": True,
                    "message": "FAISS KB index rebuilt successfully.",
                    "output": result.stdout.strip()
                }

            return {
                "success": False,
                "message": "FAISS rebuild failed.",
                "output": result.stdout.strip(),
                "error": result.stderr.strip()
            }

        except Exception as error:
            return {
                "success": False,
                "message": "Exception while rebuilding FAISS.",
                "error": str(error)
            }

    # ========================================================
    # ROLLBACK (Deletes newer files not in target snapshot)
    # ========================================================

    def rollback(self, version_name):

        selected_version = self.versions_directory / version_name

        if not selected_version.exists():
            return {
                "success": False,
                "operation": "rollback",
                "message": f"Version '{version_name}' not found."
            }

        if not selected_version.is_dir():
            return {
                "success": False,
                "operation": "rollback",
                "message": "Selected version is not a directory."
            }

        snapshot_names = {
            p.name for p in selected_version.iterdir() if p.is_file()
        }

        # Remove documents added after the target snapshot
        for existing in self.discover_documents():
            if existing.name not in snapshot_names:
                existing.unlink()

        restored_files = []
        for file_path in selected_version.iterdir():
            if file_path.is_file():
                destination = self.kb_directory / file_path.name
                shutil.copy2(str(file_path), str(destination))
                if file_path.name != "metadata.json":
                    restored_files.append(file_path.name)

        documents = self.discover_documents()
        valid_documents, _ = self.validate_documents(documents)
        self.build_manifest(valid_documents)

        faiss_result = self.rebuild_faiss_index()

        return {
            "success": True,
            "operation": "rollback",
            "version": version_name,
            "restored_files": sorted(restored_files),
            "manifest_created": self.manifest_file.exists(),
            "faiss_rebuild": faiss_result
        }

    # ========================================================
    # NORMAL UPDATE PIPELINE
    # ========================================================

    def run(
        self,
        actor_role: str = "admin",
        current_time=None,
        enforce_maintenance_window: bool = False,
        baseline_metrics=None,
        candidate_metrics=None,
        post_activation_health=None
    ):
        started = time_module.perf_counter()

        # 1. Access control check
        auth = self.controller.authorize_access(actor_role, required_role="admin")
        if not auth["authorized"]:
            latency = time_module.perf_counter() - started
            self.controller.log_monitoring_event(
                operation="kb_update",
                success=False,
                latency_seconds=latency,
                error="UNAUTHORIZED_ACCESS",
            )
            return {
                "success": False,
                "error": "UNAUTHORIZED_ACCESS",
                "message": f"Role '{actor_role}' is not authorized to update the knowledge base.",
            }

        # 2. Maintenance window check (when enforced)
        if enforce_maintenance_window and not self.controller.is_maintenance_window(current_time):
            latency = time_module.perf_counter() - started
            self.controller.log_monitoring_event(
                operation="kb_update_staged",
                success=True,
                latency_seconds=latency,
            )
            return {
                "success": False,
                "staged": True,
                "error": "OUTSIDE_MAINTENANCE_WINDOW",
                "message": "Approved update staged; activation waits for the configured maintenance window.",
            }

        previous_manifest = self.load_previous_manifest()
        previous_versions = self.list_versions()
        previous_snapshot_name = previous_versions[-1].name if previous_versions else None

        documents = self.discover_documents()
        valid, invalid = self.validate_documents(documents)

        # 3. Duplicate document detection
        unique_valid, duplicate_items = self.detect_duplicates(valid, previous_manifest)

        # 4. Prompt-injection scanning
        safe_documents, unsafe_documents = self.scan_for_prompt_injection(unique_valid)

        # 5. Pre-activation quality & grounding checks
        quality_res = self.controller.quality_check(
            previous_documents=list(previous_manifest.keys()),
            new_documents=[p.name for p in safe_documents],
            baseline_metrics=baseline_metrics,
            candidate_metrics=candidate_metrics,
        )
        grounding_res = self.controller.grounding_check([str(p) for p in safe_documents]) if safe_documents else {"passed": True}

        if not self.controller.approve_update(quality_res, grounding_res):
            retry_entry = self.controller.record_failure(
                quality_res.get("reason", "Quality check failed"),
                current_time=current_time,
            )
            latency = time_module.perf_counter() - started
            self.controller.log_monitoring_event(
                operation="kb_update",
                success=False,
                latency_seconds=latency,
                error=quality_res.get("reason"),
            )
            return {
                "success": False,
                "error": "QUALITY_CHECK_FAILED",
                "quality": quality_res,
                "grounding": grounding_res,
                "retry": retry_entry,
            }

        quarantined_invalid = self.quarantine_invalid_files(invalid)
        quarantined_duplicates = self.quarantine_duplicate_files(duplicate_items)
        quarantined_injection = self.quarantine_injection_files(unsafe_documents)

        # 6. Incremental change detection
        new_files, modified_files, unchanged_files, deleted_files = self.detect_changes(
            safe_documents,
            previous_manifest
        )

        kb_changed = bool(
            new_files
            or modified_files
            or deleted_files
            or quarantined_invalid
            or quarantined_duplicates
            or quarantined_injection
        )

        snapshot = None
        faiss_result = None

        if kb_changed or not self.manifest_file.exists():
            snapshot = self.create_snapshot(safe_documents)

        if kb_changed:
            faiss_result = self.rebuild_faiss_index()
            if not faiss_result.get("success", False):
                retry_entry = self.controller.record_failure(
                    faiss_result.get("error") or faiss_result.get("message", "FAISS rebuild failed"),
                    current_time=current_time,
                )
                latency = time_module.perf_counter() - started
                self.controller.log_monitoring_event(
                    operation="kb_update",
                    success=False,
                    latency_seconds=latency,
                    error=faiss_result.get("message"),
                )
                return {
                    "success": False,
                    "error": "INDEX_REBUILD_FAILED",
                    "faiss_rebuild": faiss_result,
                    "retry": retry_entry,
                    "retry_schedule": self.controller.get_retry_schedule(),
                    "manifest_created": self.manifest_file.exists(),
                }

        # Update manifest ONLY after index rebuild succeeds
        self.build_manifest(safe_documents)
        self.controller.reset_retries()

        auto_rollback = None
        if snapshot is not None:
            self.controller.start_activation_watch(
                version_name=previous_snapshot_name or snapshot.name,
                activated_at=current_time,
            )
            if post_activation_health is not None and previous_snapshot_name is not None:
                auto_rollback = self.controller.evaluate_post_activation_health(
                    health_result=post_activation_health,
                    rollback_callback=self.rollback,
                    current_time=current_time,
                )

        latency = time_module.perf_counter() - started
        self.controller.log_monitoring_event(
            operation="kb_update",
            success=True,
            latency_seconds=latency,
        )

        return {
            "success": True,
            "discovered": len(documents),
            "valid": len(valid),
            "invalid": len(invalid),
            "quarantined_invalid": len(quarantined_invalid),
            "duplicates_detected": len(quarantined_duplicates),
            "quarantined_duplicates": quarantined_duplicates,
            "prompt_injection_detected": len(unsafe_documents),
            "quarantined_injection": quarantined_injection,
            "new": new_files,
            "modified": modified_files,
            "unchanged": unchanged_files,
            "deleted": deleted_files,
            "snapshot": snapshot.name if snapshot else None,
            "manifest_created": self.manifest_file.exists(),
            "faiss_rebuild_triggered": kb_changed,
            "faiss_rebuild": faiss_result,
            "quality": quality_res,
            "auto_rollback": auto_rollback,
        }


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Knowledge Base Update Pipeline"
    )

    parser.add_argument(
        "--rollback",
        type=str,
        help="Rollback KB to the specified version."
    )

    args = parser.parse_args()
    pipeline = KnowledgeBaseUpdatePipeline()

    if args.rollback:
        result = pipeline.rollback(args.rollback)
    else:
        result = pipeline.run()

    print("\nPipeline Result:")
    print(result)


if __name__ == "__main__":
    main()
