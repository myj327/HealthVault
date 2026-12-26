"""Offline integration tests for the persistent, profile-owned upload queue."""

import hashlib
import sqlite3
import tempfile
import threading
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from healthvault.ocr.pipeline import OCRProcessingError
from healthvault.web.api import create_app
from tests.healthvault.test_web_api import FakeOCRController, REPORT


PNG = b"\x89PNG\r\n\x1a\n"
BASE = "/api/profiles/batch-a"
IMPORTS = BASE + "/imports"


def files(*indexes):
    return [("files", (f"synthetic-{i}.png", PNG + bytes([i]), "image/png")) for i in indexes]


class BatchImportTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.controller = FakeOCRController(root / "records.sqlite3", knowledge_release_root=root / "releases")
        self.app = create_app(self.controller, model_extractor=Mock(side_effect=AssertionError("no model")))
        self.client = self._client("batch-a")
        self.addCleanup(self.app.state.imports.stop)

    def _client(self, name):
        client = TestClient(self.app)
        self.addCleanup(client.close)
        auth = self.app.state.auth_store
        user = auth.register(name, "synthetic-test-123", user_id=name)
        cookie, csrf = auth.create_session(user)
        client.cookies.set("hv_session", cookie)
        client.headers.update({"X-CSRF-Token": csrf})
        return client

    def complete(self, count, client=None, path=IMPORTS):
        end = time.monotonic() + 10
        while time.monotonic() < end:
            rows = (client or self.client).get(path).json()["items"]
            if len(rows) == count and all(r["status"] in {"ready", "failed"} for r in rows):
                return {r["filename"]: r for r in rows}
            time.sleep(.02)
        self.fail(f"Queue did not settle: {rows}")

    def test_async_bounded_workers_and_no_premature_drafts(self):
        gate, started = threading.Event(), threading.Event()
        lock = threading.Lock()
        seen = []
        original = self.controller.process_image

        def pause(raw, name):
            with lock:
                seen.append(name)
                if len(seen) == 2:
                    started.set()
            if not gate.wait(timeout=10):
                raise RuntimeError("timed out waiting for HTTP response")
            return original(raw, name)

        self.controller.process_image = pause
        try:
            response = self.client.post(IMPORTS, files=files(*range(30)))
            self.assertEqual(202, response.status_code)
            self.assertEqual(30, response.json()["accepted"])
            self.assertTrue(started.wait(timeout=5))
            rows = self.client.get(IMPORTS).json()["items"]
            self.assertEqual(2, sum(r["status"] == "processing" for r in rows))
            self.assertTrue(all(r["token"] is None for r in rows))
            self.assertEqual([], self.client.get(BASE + "/uploads").json()["uploads"])
        finally:
            gate.set()
        self.assertEqual(30, len(self.complete(30)))
        self.assertEqual(30, len(seen))
        self.app.state.model_extractor.assert_not_called()

    def test_fail_one_retry_only_that_file_and_reuse_complete_sibling(self):
        original = self.controller.process_image
        failed = False

        def flaky(raw, name):
            nonlocal failed
            if raw.endswith(b"\x01") and not failed:
                failed = True
                raise OCRProcessingError("合成识别失败")
            return original(raw, name)

        self.controller.process_image = Mock(side_effect=flaky)
        response = self.client.post(IMPORTS, files=files(0, 1, 0)).json()
        self.assertEqual((2, 1), (response["accepted"], response["reused"]))
        done = self.complete(2)
        bad, good = done["synthetic-1.png"], done["synthetic-0.png"]
        self.assertEqual(("failed", "ready"), (bad["status"], good["status"]))
        self.assertEqual(PNG + b"\x01", self.client.get(f"/api/drafts/{bad['token']}/image?profile_id=batch-a").content)
        repeat = self.client.post(IMPORTS, files=files(0))
        self.assertEqual(1, repeat.json()["reused"])
        self.assertEqual(409, self.client.post(f"{IMPORTS}/{good['id']}/retry").status_code)
        retry = self.client.post(f"{IMPORTS}/{bad['id']}/retry")
        self.assertEqual(202, retry.status_code)
        done = self.complete(2)
        self.assertEqual(good, done["synthetic-0.png"])
        repaired = done["synthetic-1.png"]
        self.assertEqual(("ready", 2, None), (repaired["status"], repaired["attempts"], repaired["error"]))
        self.assertNotEqual(bad["token"], repaired["token"])
        self.assertEqual(3, self.controller.process_image.call_count)

    def test_session_csrf_and_same_content_across_accounts(self):
        other = self._client("batch-b")
        path = "/api/profiles/batch-b/imports"
        self.assertEqual(403, self.client.post(IMPORTS, files=files(0), headers={"X-CSRF-Token": ""}).status_code)
        self.assertEqual(404, other.post(IMPORTS, files=files(0)).status_code)
        self.client.post(IMPORTS, files=files(0))
        item = self.complete(1)["synthetic-0.png"]
        self.assertEqual(404, other.get(IMPORTS).status_code)
        self.assertEqual([], other.get(path).json()["items"])
        self.assertEqual(404, other.post(f"{path}/{item['id']}/retry").status_code)
        self.assertEqual(404, other.get(f"/api/drafts/{item['token']}?profile_id=batch-b").status_code)
        self.assertEqual(1, other.post(path, files=files(0)).json()["accepted"])
        self.assertNotEqual(item["token"], self.complete(1, other, path)["synthetic-0.png"]["token"])

    def test_failed_image_manual_review_preserves_edited_source_and_original(self):
        self.controller.process_image = Mock(side_effect=OCRProcessingError("合成识别失败"))
        self.client.post(IMPORTS, files=files(3))
        item = self.complete(1)["synthetic-3.png"]
        self.assertEqual("failed", item["status"])
        body = {"profile_id": "batch-a", "report_text": REPORT + "\n复诊计划：1个月后复查"}
        response = self.client.put(f"/api/drafts/{item['token']}", json={**body, "reviewed": True})
        self.assertEqual(200, response.status_code)
        draft = response.json()
        self.assertEqual(hashlib.sha256(b"").hexdigest(), draft["ocr_text_sha256"])
        clinical = draft["preview"]["clinical_items"][0]
        self.assertEqual("ocr_edited", clinical["source_type"])
        self.assertIsNone(clinical["confidence"])
        self.assertEqual("ready", self.complete(1)["synthetic-3.png"]["status"])
        self.assertEqual(409, self.client.post(f"{IMPORTS}/{item['id']}/retry").status_code)
        self.assertEqual(0, self.client.get(BASE + "/timeline").json()["report_count"])
        body.update(preview_sha256=draft["preview_sha256"], acknowledged=True)
        result = self.client.post(f"/api/drafts/{draft['token']}/confirm", json=body)
        self.assertEqual("confirmed", result.json()["status"])
        report_id = self.client.get(BASE + "/timeline").json()["timeline"][0]["report_id"]
        self.assertEqual(PNG + b"\x03", self.client.get(f"{BASE}/reports/{report_id}/original").content)
        self.app.state.model_extractor.assert_not_called()

    def test_shutdown_reopens_only_pending_and_interrupted_files(self):
        self.client.post(IMPORTS, files=files(0))
        done = self.complete(1)["synthetic-0.png"]
        with patch.object(self.app.state.imports._pool, "submit"):
            self.client.post(IMPORTS, files=files(1, 2))
        self.app.state.imports.stop()
        # Simulate a process disappearing after it claimed one task.
        with closing(sqlite3.connect(self.app.state.draft_store.path)) as db, db:
            db.execute("""UPDATE report_uploads SET payload=json_set(payload,'$.processing_status','processing')
                WHERE json_extract(payload,'$.image_filename')='synthetic-1.png'""")
        self.controller.process_image = Mock(wraps=self.controller.process_image)
        with TestClient(create_app(self.controller)) as reopened:
            reopened.cookies.update(self.client.cookies)
            rows = self.complete(3, reopened)
            self.assertEqual(done, rows["synthetic-0.png"])
            self.assertTrue(all(item["status"] == "ready" for item in rows.values()))
            self.assertEqual(2, self.controller.process_image.call_count)

    def test_new_upload_opens_directly_in_local_review_without_confirming(self):
        self.controller.process_image = Mock(return_value={
            "text": "项目 缩写 结果 单位 参考值\n白细胞\nWBC 5 10^9/L 4-9\nHCT 40 % 30-50\nPLT 150 10^9/L",
            "blocks": [], "confidence": {},
        })
        self.client.post(IMPORTS, files=files(4))
        item = self.complete(1)["synthetic-4.png"]
        draft = self.client.get(f"/api/drafts/{item['token']}?profile_id=batch-a").json()
        self.assertEqual(3, len(draft["review_preview"]["indicators"]))
        self.assertFalse(draft["review_preview"]["can_confirm"])
        self.assertIsNone(draft["preview_sha256"])
        self.app.state.model_extractor.assert_not_called()

    def test_review_confirmation_is_explicit_idempotent_and_updates_queue_token(self):
        self.client.post(IMPORTS, files=files(4))
        item = self.complete(1)["synthetic-4.png"]
        token = item["token"]
        draft = self.client.get(f"/api/drafts/{token}?profile_id=batch-a").json()
        self.assertIsNone(draft["preview_sha256"])
        self.assertEqual(0, self.client.get(BASE + "/timeline").json()["report_count"])
        body = {"profile_id": "batch-a", "report_text": REPORT}
        reviewed = self.client.put(f"/api/drafts/{token}", json={**body, "reviewed": True}).json()
        self.assertEqual(reviewed["token"], self.complete(1)["synthetic-4.png"]["token"])
        url = f"/api/drafts/{reviewed['token']}/confirm"
        body.update(preview_sha256=reviewed["preview_sha256"], acknowledged=False)
        self.assertEqual(409, self.client.post(url, json=body).status_code)
        body["acknowledged"] = True
        self.assertEqual("confirmed", self.client.post(url, json=body).json()["status"])
        self.assertEqual("already_confirmed", self.client.post(url, json=body).json()["status"])
        self.assertEqual(1, self.client.get(BASE + "/timeline").json()["report_count"])
        self.assertEqual([], self.client.get(IMPORTS).json()["items"])

    def test_mixed_pdf_images_invalid_inputs_and_archive(self):
        import pymupdf
        with pymupdf.open() as doc:
            doc.new_page().insert_text((40, 40), "Synthetic HealthVault report for batch PDF test")
            pdf = doc.tobytes()
        mixed = files(0) + [("files", ("synthetic.pdf", pdf)), ("files", ("invalid.png", b"not_png"))]
        self.assertEqual(413, self.client.post(IMPORTS, files=files(*range(51))).status_code)
        result = self.client.post(IMPORTS, files=mixed).json()
        self.assertEqual("invalid.png", result["rejected"][0]["filename"])
        item = self.complete(2)["synthetic.pdf"]
        draft = self.client.get(f"/api/drafts/{item['token']}?profile_id=batch-a").json()
        self.assertEqual("pdf", draft["input_kind"])
        self.assertIn("Synthetic", draft["report_text"])
        self.assertEqual(200, self.client.post(f"/api/drafts/{item['token']}/archive").status_code)
        self.assertEqual(["synthetic-0.png"], list(self.complete(1)))
        repeated = self.client.post(IMPORTS, files=[mixed[1]]).json()
        self.assertEqual((0, 1), (repeated["accepted"], repeated["reused"]))
        self.assertEqual(["synthetic-0.png"], [row["filename"] for row in repeated["items"]])
        self.assertEqual(200, self.client.post(f"/api/drafts/{item['token']}/restore").status_code)
        self.assertEqual(item, self.complete(2)["synthetic.pdf"])
