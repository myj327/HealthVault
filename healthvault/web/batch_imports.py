"""Local file intake. SQLite owns the queue; workers only carry upload IDs."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from queue import LifoQueue
from typing import Any, Callable

from fastapi import HTTPException, UploadFile

from healthvault.ocr.pipeline import OCRPipeline
from healthvault.web.drafts import Draft, DraftStore


MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_BATCH_BYTES = 128 * 1024 * 1024
MAX_BATCH_FILES = 50
WORKERS = 2
PENDING = ("queued", "processing")
PDF_LOCK = threading.RLock()  # All PyMuPDF access, including page previews, is serialized.
IMAGE_MEDIA_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def file_draft(profile_id: str, filename: str, raw: bytes, kind: str) -> Draft:
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "文件为空或超过 8 MB。")
    extension = Path(filename).suffix.lower()
    if kind == "pdf":
        if extension != ".pdf" or not raw.startswith(b"%PDF-"):
            raise HTTPException(415, "请选择有效 PDF 报告。")
        media_type = "application/pdf"
    else:
        if extension not in IMAGE_MEDIA_TYPES:
            raise HTTPException(415, "仅支持 PNG、JPG、JPEG 图片。")
        if extension == ".png" and not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise HTTPException(422, "PNG 文件内容无效。")
        if extension in {".jpg", ".jpeg"} and not raw.startswith(b"\xff\xd8\xff"):
            raise HTTPException(422, "JPEG 文件内容无效。")
        media_type = IMAGE_MEDIA_TYPES[extension]
    digest = hashlib.sha256(raw).hexdigest()
    return Draft(
        token=secrets.token_urlsafe(32), profile_id=profile_id, source_id=f"{kind}:{digest}",
        report_text="", input_kind=kind, image_bytes=raw, image_filename=Path(filename).name,
        image_media_type=media_type, image_sha256=digest, auto_extract=False,
    )


class LocalOCR:
    """Share two OCR slots between foreground uploads and background files."""

    def __init__(self, controller: Any, *, default_controller: bool) -> None:
        self._slots: LifoQueue = LifoQueue(WORKERS)
        primary = lambda raw, name: controller.process_image(raw, name)
        # RapidOCR instances keep mutable state. Load a second engine only on contention.
        self._slots.put(OCRPipeline(controller.ocr_pipeline.artifact_root).process if default_controller else primary)
        self._slots.put(primary)
        self._locks = [threading.Lock() for _ in range(64)]

    def __call__(self, raw: bytes, filename: str) -> dict[str, Any]:
        # The disk cache is keyed by content, so equal images share one writer.
        with self._locks[hashlib.sha256(raw).digest()[0] % len(self._locks)]:
            process = self._slots.get()
            try:
                return process(raw, filename)
            finally:
                self._slots.put(process)


class BatchImports:
    """Single-process dispatcher. The draft itself is the durable per-file checkpoint."""

    def __init__(self, store: DraftStore, recognize: Callable[[Draft], None]) -> None:
        self.store = store
        self.recognize = recognize
        self._pool: ThreadPoolExecutor | None = None
        self._lock = threading.Lock()
        with closing(self._connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS report_imports (
                upload_id TEXT PRIMARY KEY REFERENCES report_uploads(upload_id),
                profile_id TEXT NOT NULL, digest TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                UNIQUE(profile_id, digest)
            )""")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.store.path, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def start(self) -> None:
        with self._lock:
            if self._pool is not None:
                return
            with closing(self._connect()) as db:
                pending = db.execute("""SELECT u.upload_id FROM report_imports i
                    JOIN report_uploads u USING(upload_id, profile_id)
                    WHERE json_extract(u.payload, '$.processing_status') IN ('queued','processing')
                    ORDER BY i.rowid""").fetchall()
            self._pool = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="report-import")
            for row in pending:
                self._pool.submit(self._run, row["upload_id"])

    def stop(self) -> None:
        with self._lock:
            if self._pool is not None:
                self._pool.shutdown(wait=True, cancel_futures=True)
                self._pool = None

    def submit(self, profile_id: str, files: list[UploadFile]) -> dict[str, Any]:
        if not 1 <= len(files) <= MAX_BATCH_FILES:
            raise HTTPException(413, "每批支持 1–50 份报告。")
        if sum(file.size or 0 for file in files) > MAX_BATCH_BYTES:
            raise HTTPException(413, "整批文件不能超过 128 MB，请分批上传。")
        self.start()
        accepted, rejected = [], []
        # Commit originals and queue entries together before any worker can claim them.
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for file in files:
                name = Path(file.filename or "").name
                try:
                    draft = file_draft(profile_id, name, file.file.read(MAX_UPLOAD_BYTES + 1),
                                       "pdf" if name.lower().endswith(".pdf") else "image")
                except HTTPException as exc:
                    rejected.append({"filename": name, "error": exc.detail})
                    if len(rejected) == len(files):
                        raise
                    continue
                if db.execute("SELECT 1 FROM report_imports WHERE profile_id=? AND digest=?",
                              (profile_id, draft.image_sha256)).fetchone():
                    continue
                draft.processing_status = "queued"
                payload = asdict(draft)
                original = payload.pop("image_bytes")
                now = datetime.now(timezone.utc).isoformat(timespec="seconds")
                db.execute("""INSERT INTO report_uploads
                    (upload_id, profile_id, token, payload, original, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)""", (draft.upload_id, profile_id, draft.token,
                    json.dumps(payload, ensure_ascii=False), original, now, now))
                db.execute("INSERT INTO report_imports(upload_id,profile_id,digest) VALUES (?,?,?)",
                           (draft.upload_id, profile_id, draft.image_sha256))
                accepted.append(draft.upload_id)
        for upload_id in accepted:
            self._pool.submit(self._run, upload_id)
        return {"items": self.items(profile_id), "accepted": len(accepted), "rejected": rejected,
                "reused": len(files) - len(rejected) - len(accepted)}

    def _run(self, upload_id: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT token FROM report_uploads WHERE upload_id=?
                AND json_extract(payload, '$.processing_status') IN ('queued','processing')""",
                (upload_id,)).fetchone()
            if not row:
                return
            db.execute("UPDATE report_imports SET attempts=attempts+1 WHERE upload_id=?", (upload_id,))
            db.execute("""UPDATE report_uploads SET payload=json_set(payload, '$.processing_status', 'processing')
                WHERE upload_id=?""", (upload_id,))
        draft = self.store.get(row["token"])
        if draft is None:
            return
        try:
            self.recognize(draft)
        except Exception as exc:
            # A damaged file must not expose stack traces, filesystem paths or other reports.
            logging.getLogger(__name__).warning("Local import failed (%s)", type(exc).__name__)
            draft.processing_status = "extraction_failed"
            draft.processing_error = "本地解析失败，请重试或对照原件手工补录。"
        self.store.save(draft)

    def items(self, profile_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute("""SELECT u.upload_id AS id, u.token, i.attempts,
                json_extract(u.payload,'$.image_filename') AS filename,
                json_extract(u.payload,'$.processing_status') AS status,
                json_extract(u.payload,'$.processing_error') AS error,
                json_extract(u.payload,'$.ocr_reviewed') AS reviewed
                FROM report_imports i JOIN report_uploads u USING(upload_id, profile_id)
                WHERE i.profile_id=? AND json_extract(u.payload,'$.archived_at') IS NULL
                AND json_extract(u.payload,'$.processing_status')!='confirmed' ORDER BY i.rowid DESC""",
                (profile_id,)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            reviewed = item.pop("reviewed")
            if item["status"] in PENDING:
                item["token"] = None
            elif item["status"] == "extraction_failed" and not reviewed:
                item["status"] = "failed"
            else:
                item["status"] = "ready"
            result.append(item)
        return result

    def retry(self, profile_id: str, upload_id: str) -> dict[str, Any]:
        self.start()
        with closing(self._connect()) as db:
            row = db.execute("""SELECT u.token FROM report_imports i JOIN report_uploads u
                USING(upload_id, profile_id) WHERE i.profile_id=? AND i.upload_id=?""",
                (profile_id, upload_id)).fetchone()
        draft = self.store.get(row["token"]) if row else None
        if not draft or draft.archived_at:
            raise HTTPException(404, "导入任务不存在。")
        if draft.processing_status != "extraction_failed" or draft.ocr_reviewed:
            raise HTTPException(409, "只可重试本地识别失败的报告。")
        draft.processing_status, draft.processing_error = "queued", None
        draft.token = secrets.token_urlsafe(32)
        self.store.save(draft, previous_token=row["token"])
        self._pool.submit(self._run, upload_id)
        return {"items": self.items(profile_id)}
