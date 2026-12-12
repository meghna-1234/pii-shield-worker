"""Tests for ``squad2_pii.server`` (auth, retries, private storage, status updates, HTTP endpoints)."""

from __future__ import annotations

import io
import json
import os
import threading
import time
import unittest
import urllib.error
import urllib.request

from PIL import Image

from squad2_pii import pii_shield, server


def _png_bytes(width: int = 1000, height: int = 1400) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _sample_raw_ocr(doc_id: str = "DOC-201", storage_bucket: str | None = None) -> dict:
    w, h = 1000, 1400
    lines = [
        "CITY CARE HOSPITAL",
        "Patient: Sunita Sharma",
        "Aadhaar: 2345 6789 0123",
        "Diagnosis: Mature Cataract",
    ]
    blocks = []
    for idx, text in enumerate(lines, 1):
        y = 60 * idx
        px = [[100, y], [800, y], [800, y + 40], [100, y + 40]]
        poly = [[round(a / w, 6), round(b / h, 6)] for a, b in px]
        blocks.append({
            "block_id": idx,
            "evidence_id": f"{doc_id}:p1:b{idx}",
            "raw_text": text,
            "downstream_value": text,
            "blocked_downstream": False,
            "calibrated_confidence": 0.98,
            "bounding_box": px,
            "x": poly[0][0],
            "y": poly[0][1],
            "width": 0.7,
            "height": round(40 / h, 6),
            "polygon": poly,
        })
    page = {
        "page_number": 1,
        "image_width_px": w,
        "image_height_px": h,
        "page_action": "PARTIAL_OR_FULL_EXTRACTION",
        "rfi_reasons": [],
        "preprocessed_image_path": f"raw/{doc_id}_p1_clean.png",
        "text_blocks": blocks,
    }
    if storage_bucket:
        page["storage_bucket"] = storage_bucket
    return {
        "schema_version": "1.0",
        "coordinate_system": {
            "type": "normalized",
            "origin": "top_left",
            "units": "ratio_0_to_1",
            "reference_image": "preprocessed_page_image",
            "geometry": "bounding_box_and_polygon",
        },
        "claim_document_id": doc_id,
        "document_id": doc_id,
        "document_status": "AUTO_COMPLETE",
        "pages": [page],
    }


class _FakeResult:
    def __init__(self, data):
        self.data = data


class _FakeTableQuery:
    def __init__(self, db: "_FakeSupabase", table_name: str):
        self.db = db
        self.table_name = table_name
        self._op = "select"
        self._payload = None
        self._filters: list[tuple[str, object]] = []

    def select(self, *_args):
        self._op = "select"
        return self

    def update(self, payload: dict):
        self._op = "update"
        self._payload = dict(payload)
        return self

    def eq(self, col: str, val: object):
        self._filters.append((col, val))
        return self

    def execute(self):
        rows = self.db.tables[self.table_name]
        matched = [r for r in rows if all(r.get(k) == v for k, v in self._filters)]
        if self._op == "select":
            return _FakeResult([dict(r) for r in matched])
        if self._op == "update":
            if self.db.fail_updates_remaining > 0:
                self.db.fail_updates_remaining -= 1
                raise RuntimeError("transient postgrest timeout")
            for r in matched:
                r.update(self._payload)
            return _FakeResult([dict(r) for r in matched])
        raise NotImplementedError(self._op)


class _FakeBucket:
    def __init__(self, db: "_FakeSupabase", bucket_name: str):
        self.db = db
        self.bucket_name = bucket_name

    def download(self, key: str) -> bytes:
        if self.db.fail_downloads_remaining > 0:
            self.db.fail_downloads_remaining -= 1
            raise RuntimeError("transient storage download error")
        store = self.db.buckets.get(self.bucket_name, {})
        if key not in store:
            raise FileNotFoundError(f"{self.bucket_name}/{key} not found")
        return store[key]

    def upload(self, path: str, file: bytes, file_options: dict | None = None):
        self.db.buckets.setdefault(self.bucket_name, {})[path] = file
        return {"path": path, "options": file_options}


class _FakeStorage:
    def __init__(self, db: "_FakeSupabase"):
        self.db = db

    def from_(self, bucket_name: str) -> _FakeBucket:
        return _FakeBucket(self.db, bucket_name)


class _FakeSupabase:
    def __init__(self, cases: list[dict], docs: list[dict], buckets: dict[str, dict[str, bytes]]):
        self.tables = {"claims_cases": cases, "claim_documents": docs}
        self.buckets = buckets
        self.storage = _FakeStorage(self)
        self.fail_downloads_remaining = 0
        self.fail_updates_remaining = 0

    def table(self, name: str) -> _FakeTableQuery:
        return _FakeTableQuery(self, name)


class WorkerAuthTests(unittest.TestCase):
    def test_verify_bearer_token(self):
        self.assertEqual(server.verify_bearer_token(None, None)[:2], (False, 503))
        self.assertEqual(server.verify_bearer_token(None, "secret")[:2], (False, 401))
        self.assertEqual(server.verify_bearer_token("Basic abc", "secret")[:2], (False, 401))
        self.assertEqual(server.verify_bearer_token("Bearer wrong", "secret")[:2], (False, 403))
        self.assertEqual(server.verify_bearer_token("Bearer secret", "secret")[:2], (True, 200))


class WorkerProcessingTests(unittest.TestCase):
    def test_processes_private_bucket_and_updates_status_with_retry(self):
        case_id = "11111111-1111-1111-1111-111111111111"
        doc_id = "22222222-2222-2222-2222-222222222222"
        raw_doc = _sample_raw_ocr("DOC-201", storage_bucket="raw-medical-docs")
        sb = _FakeSupabase(
            cases=[{
                "case_id": case_id,
                "case_number": "CASE-001",
                "pipeline_stage": "PENDING_PII",
            }],
            docs=[{
                "doc_id": doc_id,
                "case_id": case_id,
                "file_name": "discharge.pdf",
                "processing_status": "PENDING_PII",
                "raw_ocr_json": raw_doc,
                "redacted_ocr_json": None,
            }],
            buckets={
                "raw-medical-docs": {"raw/DOC-201_p1_clean.png": _png_bytes()},
                "processed-previews": {},
            },
        )
        # Simulate one transient DB update failure to verify retry handling.
        sb.fail_updates_remaining = 1

        svc = server.PiiWorkerService(client_factory=lambda: sb, max_retries=2, retry_base_seconds=0.01)
        try:
            res = svc.run_cases(case_numbers=["CASE-001"])
        finally:
            svc.shutdown()

        self.assertEqual(res["cases_matched"], 1)
        case_res = res["results"][0]
        self.assertEqual(case_res["status"], "completed")
        self.assertEqual(case_res["pipeline_stage"], "PENDING_FHIR")

        doc_row = sb.tables["claim_documents"][0]
        self.assertEqual(doc_row["processing_status"], "PENDING_FHIR")
        self.assertEqual(doc_row["redacted_ocr_json"]["pages"][0]["image_status"], "MASKED")
        self.assertEqual(
            doc_row["redacted_ocr_json"]["pages"][0]["text_blocks"][1]["bounding_box"],
            raw_doc["pages"][0]["text_blocks"][1]["bounding_box"],
        )
        self.assertNotIn("Sunita", json.dumps(doc_row["redacted_ocr_json"]))
        self.assertNotIn("2345 6789 0123", json.dumps(doc_row["redacted_ocr_json"]))
        self.assertIn("masked/CASE-001/DOC-201_p1_masked.png", sb.buckets["processed-previews"])

        case_row = sb.tables["claims_cases"][0]
        self.assertEqual(case_row["pipeline_stage"], "PENDING_FHIR")
        self.assertIsNotNone(case_row["sanitized_master_bundle_json"])

    def test_unrecoverable_error_marks_document_failed(self):
        case_id = "33333333-3333-3333-3333-333333333333"
        doc_id = "44444444-4444-4444-4444-444444444444"
        sb = _FakeSupabase(
            cases=[{
                "case_id": case_id,
                "case_number": "CASE-ERR",
                "pipeline_stage": "PENDING_PII",
            }],
            docs=[{
                "doc_id": doc_id,
                "case_id": case_id,
                "file_name": "broken.pdf",
                "processing_status": "PENDING_PII",
                "raw_ocr_json": {"pages": [{"text_blocks": "invalid-not-a-list"}]},
                "redacted_ocr_json": None,
            }],
            buckets={"processed-previews": {}},
        )
        svc = server.PiiWorkerService(client_factory=lambda: sb, max_retries=1, retry_base_seconds=0.0)
        try:
            res = svc.run_cases(case_numbers=["CASE-ERR"])
        finally:
            svc.shutdown()

        self.assertEqual(res["results"][0]["status"], "incomplete")
        doc_row = sb.tables["claim_documents"][0]
        self.assertEqual(doc_row["processing_status"], "FAILED")
        self.assertEqual(doc_row["pii_redaction_audit"]["status"], "FAILED")


class WorkerHttpTests(unittest.TestCase):
    def setUp(self):
        self.case_id = "55555555-5555-5555-5555-555555555555"
        self.doc_id = "66666666-6666-6666-6666-666666666666"
        self.sb = _FakeSupabase(
            cases=[{
                "case_id": self.case_id,
                "case_number": "CASE-HTTP-1",
                "pipeline_stage": "PENDING_PII",
            }],
            docs=[{
                "doc_id": self.doc_id,
                "case_id": self.case_id,
                "file_name": "lab.pdf",
                "processing_status": "PENDING_PII",
                "raw_ocr_json": _sample_raw_ocr("DOC-HTTP-1"),
                "redacted_ocr_json": None,
            }],
            buckets={
                "processed-previews": {"raw/DOC-HTTP-1_p1_clean.png": _png_bytes()},
            },
        )
        self.secret = "test-worker-secret-123"
        svc = server.PiiWorkerService(client_factory=lambda: self.sb, max_retries=1, retry_base_seconds=0.0)
        self.httpd, self.svc = server.create_server(
            host="127.0.0.1",
            port=0,
            service=svc,
            secret_provider=lambda: self.secret,
        )
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.svc.shutdown()
        self.thread.join(timeout=2)

    def _req(self, path: str, method: str = "GET", body: dict | None = None, token: str | None = None):
        headers = {}
        data = None
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, headers=headers, method=method)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_health_auth_dispatch_and_shield(self):
        status, health = self._req("/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["pii_shield_version"], pii_shield.VERSION)

        # Unauthenticated / wrong token rejected
        status, _ = self._req("/dispatch", method="POST", body={"case_number": "CASE-HTTP-1"})
        self.assertEqual(status, 401)
        status, _ = self._req("/dispatch", method="POST", body={"case_number": "CASE-HTTP-1"}, token="bad")
        self.assertEqual(status, 403)

        # Direct /shield smoke test
        status, shielded = self._req(
            "/shield",
            method="POST",
            body={"document_id": "D1", "pages": [{"page_number": 1, "text": "Patient: Sunita Sharma\nPAN: ABCDE1234F"}]},
            token=self.secret,
        )
        self.assertEqual(status, 200)
        masked = shielded["documents"][0]["masked_text"]
        self.assertNotIn("Sunita", masked)
        self.assertNotIn("ABCDE1234F", masked)

        # Async /dispatch -> poll /jobs/<job_id>
        status, job = self._req("/dispatch", method="POST", body={"case_number": "CASE-HTTP-1"}, token=self.secret)
        self.assertEqual(status, 202)
        job_id = job["job_id"]

        for _ in range(50):
            s_code, job_state = self._req(f"/jobs/{job_id}", token=self.secret)
            self.assertEqual(s_code, 200)
            if job_state["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        self.assertEqual(job_state["status"], "completed")
        self.assertEqual(self.sb.tables["claims_cases"][0]["pipeline_stage"], "PENDING_FHIR")


if __name__ == "__main__":
    unittest.main()
