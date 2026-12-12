"""HTTP worker wrapping the unmodified ``squad2_pii`` package.

Exposes authenticated endpoints so Supabase Edge Functions (``pii-shield-dispatch``)
or local callers can trigger PII masking jobs with retries, per-case locking,
private storage access, and structured processing-status updates.
"""

from __future__ import annotations

import copy
import hmac
import json
import logging
import os
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from . import db_runner, ner_layer, pii_shield

LOG = logging.getLogger("squad2_pii.server")

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8080
MAX_BODY_BYTES = 10 * 1024 * 1024  # 10 MiB


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_env() -> None:
    """Load ``.env`` from the python-worker root if python-dotenv is installed."""
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path)
    except ImportError:
        # Minimal fallback parser when python-dotenv is not installed
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(0.0, float(raw))
    except ValueError:
        return default


def create_supabase_client():
    """Create an authenticated Supabase client using the server-side service_role key."""
    _load_env()
    url = os.getenv("SUPABASE_URL", "").strip()
    key = (os.getenv("SUPABASE_SERVICE_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip()
    if not url or not key:
        raise RuntimeError("Missing SUPABASE_URL or SUPABASE_SERVICE_KEY environment variable.")
    from supabase import create_client
    return create_client(url, key)


def verify_bearer_token(auth_header: Optional[str], expected_secret: Optional[str]) -> tuple[bool, int, str]:
    """Constant-time verification of ``Authorization: Bearer <secret>``."""
    if not expected_secret:
        return False, 503, "Worker authentication secret (PII_SHIELD_WORKER_SECRET) is not configured."
    if not auth_header:
        return False, 401, "Missing Authorization header."
    parts = auth_header.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        return False, 401, "Invalid Authorization header format; expected Bearer token."
    token = parts[1].strip()
    if not hmac.compare_digest(token.encode("utf-8"), expected_secret.encode("utf-8")):
        return False, 403, "Invalid bearer token."
    return True, 200, "ok"


def localise_private_images(sb: Any, raw_doc: dict, tmp_dir: str) -> dict:
    """Download page images from private or preview Supabase Storage buckets.

    First delegates to ``db_runner.localise_images`` (which reads ``processed-previews``),
    and then falls back to ``pg.storage_bucket`` or ``PII_PRIVATE_STORAGE_BUCKET``
    (e.g., ``raw-medical-docs``) for any page whose ``preprocessed_image_path`` is
    still an un-downloaded storage key.
    """
    raw_doc = db_runner.localise_images(sb, raw_doc, tmp_dir)
    default_private_bucket = os.getenv("PII_PRIVATE_STORAGE_BUCKET", "raw-medical-docs").strip()

    for pg in raw_doc.get("pages", []):
        if not isinstance(pg, dict):
            continue
        key = pg.get("preprocessed_image_path")
        if not key or os.path.isfile(key):
            continue
        bucket = pg.get("storage_bucket") or default_private_bucket
        if not bucket or bucket == db_runner.PREVIEW_BUCKET:
            continue
        try:
            data = sb.storage.from_(bucket).download(key)
            local = Path(tmp_dir) / "in" / Path(key).name
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(data)
            pg["preprocessed_image_path"] = str(local)
        except Exception as exc:
            LOG.warning("Private storage download failed (bucket=%s, key=%s): %s", bucket, key, exc)
    return raw_doc


def _record_document_failure(sb: Any, doc_id: str, exc: Exception, attempts: int, dry: bool) -> None:
    if dry:
        return
    try:
        sb.table("claim_documents").update({
            "processing_status": "FAILED",
            "rfi_reason": f"PII Shield worker error: {type(exc).__name__}",
            "pii_redaction_audit": {
                "pii_shield_version": pii_shield.VERSION,
                "status": "FAILED",
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:500],
                "attempts": attempts,
                "failed_at_utc": _utc_now(),
            },
        }).eq("doc_id", doc_id).execute()
    except Exception as update_exc:
        LOG.error("Failed to record FAILED status for doc %s: %s", doc_id, update_exc)


def _record_case_failure(sb: Any, case_uuid: str, exc: Exception, attempts: int, dry: bool) -> None:
    if dry:
        return
    try:
        sb.table("claims_cases").update({
            "pii_audit_summary": {
                "status": "FAILED",
                "error_type": type(exc).__name__,
                "error_message": str(exc)[:500],
                "attempts": attempts,
                "failed_at_utc": _utc_now(),
            },
        }).eq("case_id", case_uuid).execute()
    except Exception as update_exc:
        LOG.error("Failed to record case failure summary for %s: %s", case_uuid, update_exc)


class PiiWorkerService:
    """Thread-safe coordinator for running ``squad2_pii`` jobs with retries and status tracking."""

    def __init__(
        self,
        client_factory: Callable[[], Any] = create_supabase_client,
        max_retries: Optional[int] = None,
        retry_base_seconds: Optional[float] = None,
        max_workers: Optional[int] = None,
    ) -> None:
        self._client_factory = client_factory
        self.max_retries = _env_int("PII_WORKER_MAX_RETRIES", 3) if max_retries is None else max_retries
        self.retry_base_seconds = (
            _env_float("PII_WORKER_RETRY_BASE_SEC", 1.0) if retry_base_seconds is None else retry_base_seconds
        )
        pool_size = _env_int("PII_WORKER_CONCURRENCY", 2) or 1 if max_workers is None else max(1, max_workers)
        self._executor = ThreadPoolExecutor(max_workers=pool_size, thread_name_prefix="pii-worker")
        self._jobs_lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._case_locks_guard = threading.Lock()
        self._case_locks: dict[str, threading.Lock] = {}

    def _lock_for_case(self, case_key: str) -> threading.Lock:
        with self._case_locks_guard:
            lock = self._case_locks.get(case_key)
            if lock is None:
                lock = threading.Lock()
                self._case_locks[case_key] = lock
            return lock

    def _with_retry(self, fn: Callable[[], Any], label: str) -> tuple[Any, int]:
        last_exc: Optional[Exception] = None
        total_attempts = max(1, self.max_retries + 1)
        for attempt in range(1, total_attempts + 1):
            try:
                return fn(), attempt
            except Exception as exc:
                last_exc = exc
                if attempt >= total_attempts:
                    break
                delay = self.retry_base_seconds * (2 ** (attempt - 1))
                LOG.warning("%s failed on attempt %d/%d (%s); retrying in %.2fs",
                            label, attempt, total_attempts, exc, delay)
                if delay > 0:
                    time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def _process_single_case(self, sb: Any, case: dict[str, Any], dry: bool) -> dict[str, Any]:
        cn = case["case_number"]
        cu = case["case_id"]
        lock = self._lock_for_case(str(cn or cu))
        with lock:
            # Re-check case stage inside lock so coalesced dispatches are idempotent.
            current_rows = (
                sb.table("claims_cases")
                .select("case_id, case_number, pipeline_stage")
                .eq("case_id", cu)
                .execute()
                .data
                or []
            )
            if not current_rows or current_rows[0].get("pipeline_stage") != db_runner.STAGE_IN:
                stage = current_rows[0].get("pipeline_stage") if current_rows else "NOT_FOUND"
                return {
                    "case_id": cu,
                    "case_number": cn,
                    "status": "skipped",
                    "pipeline_stage": stage,
                    "documents_processed": 0,
                }

            docs = db_runner.fetch_docs(sb, cu)
            outs: list[dict[str, Any]] = []
            all_ok = True
            doc_summaries: list[dict[str, Any]] = []

            for row in docs:
                doc_id = row["doc_id"]
                status = row.get("processing_status")
                raw_json = row.get("raw_ocr_json")

                if status != db_runner.DOC_IN or not isinstance(raw_json, dict):
                    if status in (db_runner.DOC_OUT, "COMPLETED") and isinstance(row.get("redacted_ocr_json"), dict):
                        outs.append(row["redacted_ocr_json"])
                        doc_summaries.append({"doc_id": doc_id, "status": "reused", "processing_status": status})
                    else:
                        all_ok = False
                        doc_summaries.append({"doc_id": doc_id, "status": "skipped", "processing_status": status})
                    continue

                def _run_doc() -> tuple[dict[str, Any], bool]:
                    with tempfile.TemporaryDirectory() as tmp:
                        img_dir = str(Path(tmp) / "masked")
                        os.makedirs(img_dir, exist_ok=True)
                        raw = localise_private_images(sb, copy.deepcopy(raw_json), tmp)
                        out = db_runner.run_squad2(raw, cn, img_dir)
                        out = db_runner.upload_masked_images(sb, out, cn, img_dir, dry)
                    ready_flag = db_runner.save_document(sb, doc_id, out, dry)
                    return out, ready_flag

                try:
                    (out, ready), attempts = self._with_retry(_run_doc, f"doc {doc_id}")
                    outs.append(out)
                    all_ok &= ready
                    doc_summaries.append({
                        "doc_id": doc_id,
                        "status": "ok" if ready else "held",
                        "processing_status": db_runner.DOC_OUT if ready else status,
                        "total_redactions": out.get("total_redactions", 0),
                        "attempts": attempts,
                    })
                except Exception as exc:
                    all_ok = False
                    attempts = max(1, self.max_retries + 1)
                    _record_document_failure(sb, doc_id, exc, attempts, dry)
                    _record_case_failure(sb, cu, exc, attempts, dry)
                    doc_summaries.append({
                        "doc_id": doc_id,
                        "status": "failed",
                        "processing_status": "FAILED",
                        "error": str(exc),
                        "attempts": attempts,
                    })

            if outs and all_ok:
                _, case_attempts = self._with_retry(
                    lambda: db_runner.save_case(sb, cu, cn, outs, dry),
                    f"save_case {cn}",
                )
                return {
                    "case_id": cu,
                    "case_number": cn,
                    "status": "completed",
                    "pipeline_stage": db_runner.STAGE_OUT,
                    "documents_processed": len(doc_summaries),
                    "documents": doc_summaries,
                    "attempts": case_attempts,
                    "dry_run": dry,
                }

            return {
                "case_id": cu,
                "case_number": cn,
                "status": "incomplete",
                "pipeline_stage": db_runner.STAGE_IN,
                "documents_processed": len(doc_summaries),
                "documents": doc_summaries,
                "dry_run": dry,
            }

    def run_cases(
        self,
        case_numbers: Optional[list[str]] = None,
        case_id: Optional[str] = None,
        dry: bool = False,
    ) -> dict[str, Any]:
        """Fetch matching ``PENDING_PII`` cases and process them via ``squad2_pii``."""
        sb, conn_attempts = self._with_retry(self._client_factory, "supabase_connect")

        def _fetch() -> list[dict[str, Any]]:
            if case_id and not case_numbers:
                rows = (
                    sb.table("claims_cases")
                    .select("case_id, case_number, pipeline_stage")
                    .eq("case_id", case_id)
                    .eq("pipeline_stage", db_runner.STAGE_IN)
                    .execute()
                    .data
                    or []
                )
                return rows
            return db_runner.fetch_cases(sb, case_numbers or None)

        cases, _ = self._with_retry(_fetch, "fetch_cases")
        results = [self._process_single_case(sb, c, dry) for c in cases]
        return {
            "status": "completed",
            "connect_attempts": conn_attempts,
            "cases_matched": len(cases),
            "results": results,
            "completed_at_utc": _utc_now(),
        }

    def submit_job(
        self,
        case_numbers: Optional[list[str]] = None,
        case_id: Optional[str] = None,
        dry: bool = False,
        trigger_source: str = "http",
    ) -> dict[str, Any]:
        """Queue an asynchronous worker job and return its metadata immediately."""
        job_id = str(uuid.uuid4())
        job = {
            "job_id": job_id,
            "status": "queued",
            "trigger_source": trigger_source,
            "case_numbers": case_numbers or [],
            "case_id": case_id,
            "dry_run": dry,
            "created_at_utc": _utc_now(),
            "started_at_utc": None,
            "completed_at_utc": None,
            "result": None,
            "error": None,
        }
        with self._jobs_lock:
            self._jobs[job_id] = job

        def _execute() -> None:
            with self._jobs_lock:
                self._jobs[job_id]["status"] = "running"
                self._jobs[job_id]["started_at_utc"] = _utc_now()
            try:
                res = self.run_cases(case_numbers=case_numbers, case_id=case_id, dry=dry)
                with self._jobs_lock:
                    self._jobs[job_id]["status"] = "completed"
                    self._jobs[job_id]["completed_at_utc"] = _utc_now()
                    self._jobs[job_id]["result"] = res
            except Exception as exc:
                LOG.exception("Background job %s failed", job_id)
                with self._jobs_lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["completed_at_utc"] = _utc_now()
                    self._jobs[job_id]["error"] = f"{type(exc).__name__}: {exc}"

        self._executor.submit(_execute)
        return dict(job)

    def get_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True)


def make_handler(service: PiiWorkerService, secret_provider: Callable[[], Optional[str]]):
    """Create a request handler class bound to ``service`` and ``secret_provider``."""

    class WorkerHandler(BaseHTTPRequestHandler):
        server_version = f"PiiShieldWorker/{pii_shield.VERSION}"

        def log_message(self, fmt: str, *args: Any) -> None:
            LOG.info("%s - %s", self.address_string(), fmt % args)

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _authorize(self) -> bool:
            ok, code, msg = verify_bearer_token(self.headers.get("Authorization"), secret_provider())
            if not ok:
                self._send_json(code, {"error": msg})
            return ok

        def _read_json(self) -> Optional[dict[str, Any]]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header."})
                return None
            if length < 0 or length > MAX_BODY_BYTES:
                self._send_json(413, {"error": f"Request body exceeds {MAX_BODY_BYTES} bytes."})
                return None
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"Invalid JSON payload: {exc}"})
                return None
            if not isinstance(data, dict):
                self._send_json(400, {"error": "JSON payload must be an object."})
                return None
            return data

        def do_GET(self) -> None:
            path = urlparse(self.path).path.rstrip("/") or "/"
            if path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "pii_shield_version": pii_shield.VERSION,
                    "ner": ner_layer.status(),
                    "pillow_available": pii_shield.HAS_PIL,
                })
                return

            if not self._authorize():
                return

            if path.startswith("/jobs/"):
                job_id = path[len("/jobs/"):].strip()
                job = service.get_job(job_id)
                if job is None:
                    self._send_json(404, {"error": "Job not found.", "job_id": job_id})
                    return
                self._send_json(200, job)
                return

            self._send_json(404, {"error": "Not found."})

        def do_POST(self) -> None:
            if not self._authorize():
                return

            path = urlparse(self.path).path.rstrip("/") or "/"
            data = self._read_json()
            if data is None:
                return

            if path in ("/dispatch", "/run-sync"):
                case_numbers = data.get("case_numbers")
                if case_numbers is None and data.get("case_number"):
                    case_numbers = [str(data["case_number"])]
                elif isinstance(case_numbers, str):
                    case_numbers = [case_numbers]
                elif case_numbers is not None and not isinstance(case_numbers, list):
                    self._send_json(400, {"error": "case_numbers must be a list of strings."})
                    return

                case_id = str(data["case_id"]) if data.get("case_id") else None
                dry = bool(data.get("dry_run", False))
                trigger_source = str(data.get("trigger_source") or "http")

                if path == "/dispatch":
                    job = service.submit_job(
                        case_numbers=case_numbers,
                        case_id=case_id,
                        dry=dry,
                        trigger_source=trigger_source,
                    )
                    self._send_json(202, job)
                    return

                try:
                    res = service.run_cases(case_numbers=case_numbers, case_id=case_id, dry=dry)
                    self._send_json(200, res)
                except Exception as exc:
                    LOG.exception("Synchronous run failed")
                    self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
                return

            if path == "/shield":
                payload = data.get("reader_json", data)
                include_held = bool(data.get("include_held", False))
                try:
                    out = pii_shield.shield(payload, include_held=include_held)
                    self._send_json(200, out)
                except Exception as exc:
                    LOG.exception("Direct /shield execution failed")
                    self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
                return

            self._send_json(404, {"error": "Not found."})

    return WorkerHandler


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    service: Optional[PiiWorkerService] = None,
    secret_provider: Optional[Callable[[], Optional[str]]] = None,
) -> tuple[ThreadingHTTPServer, PiiWorkerService]:
    svc = service or PiiWorkerService()
    get_secret = secret_provider or (lambda: os.getenv("PII_SHIELD_WORKER_SECRET", "").strip() or None)
    httpd = ThreadingHTTPServer((host, port), make_handler(svc, get_secret))
    return httpd, svc


def main() -> None:
    _load_env()
    logging.basicConfig(
        level=os.getenv("PII_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    if not os.getenv("PII_SHIELD_WORKER_SECRET", "").strip():
        sys.exit("Refusing to start without PII_SHIELD_WORKER_SECRET set.")
    host = os.getenv("PII_WORKER_HOST", DEFAULT_HOST)
    port = int(os.getenv("PORT", os.getenv("PII_WORKER_PORT", str(DEFAULT_PORT))))
    httpd, svc = create_server(host=host, port=port)
    LOG.info("PII Shield worker listening on http://%s:%d (ner=%s)", host, port, ner_layer.status())
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        LOG.info("Shutting down PII Shield worker...")
    finally:
        httpd.server_close()
        svc.shutdown()


if __name__ == "__main__":
    main()
