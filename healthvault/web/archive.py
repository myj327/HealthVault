"""Profile-owned visit notes, report classification and reversible, bounded visit routines."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date
from typing import Literal
from uuid import UUID

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Form(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Observation(Form):
    label: str = Field(min_length=1, max_length=50)
    site: str = Field(min_length=1, max_length=100)
    side: Literal["左", "右", "双侧", "未注明"] = "未注明"
    state: Literal["有", "未见", "待核对"]
    size: str = Field(default="", max_length=80)
    shape: str = Field(default="", max_length=240)

    @model_validator(mode="after")
    def clear_negative(self):
        if self.state == "未见" and (self.size or self.shape):
            raise ValueError("未见所述发现，不能同时填写大小或形态")
        return self


class Label(Form):
    department: str = Field(min_length=1, max_length=60)
    kind: Literal["检验报告", "影像报告", "检查报告", "门诊病历", "住院记录", "医嘱", "处方", "其他"]


class Entry(Label):
    date_of_visit: date
    facility: str = Field(default="", max_length=120)
    notes: str = Field(default="", max_length=8000)
    advice: str = Field(default="", max_length=4000)
    findings: list[Observation] = Field(default_factory=list, max_length=30)
    version: int = Field(ge=0)

    @model_validator(mode="after")
    def has_content(self):
        if not (self.notes or self.advice or self.findings):
            raise ValueError("请填写就诊内容、医嘱或检查所见")
        return self


class Routine(Form):
    version: int = Field(ge=0)
    steps: list[Literal["match_advice", "group_sites"]] = Field(max_length=2)

    @model_validator(mode="after")
    def unique_steps(self):
        if len(set(self.steps)) != len(self.steps):
            raise ValueError("不能重复保存步骤")
        return self


def mount_archive(app, require_profile):
    @contextmanager
    def connection():
        db = sqlite3.connect(app.state.controller.record_repository.database_path)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.executescript("""
            CREATE TABLE IF NOT EXISTS personal_entries (
                profile TEXT NOT NULL, id TEXT NOT NULL, version INTEGER NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (profile,id));
            CREATE TABLE IF NOT EXISTS personal_labels (
                profile TEXT NOT NULL, report TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY(profile,report),
                FOREIGN KEY(profile,report) REFERENCES confirmed_reports(profile_id,report_id));
            CREATE TABLE IF NOT EXISTS visit_routines (
                profile TEXT NOT NULL, version INTEGER NOT NULL, steps TEXT NOT NULL,
                PRIMARY KEY(profile,version));
            """)
            with db:
                yield db
        finally:
            db.close()

    base = "/api/profiles/{profile_id}/archive"

    def routine(db, owner):
        rows = db.execute("SELECT version,steps FROM visit_routines WHERE profile=? ORDER BY version DESC LIMIT 2", (owner,)).fetchall()
        return {"version": rows[0][0] if rows else 0, "steps": json.loads(rows[0][1]) if rows else [],
                "previous": json.loads(rows[1][1]) if len(rows) > 1 else []}

    @app.get(base)
    def archive(request: Request, profile_id: str):
        owner = require_profile(request, profile_id)
        with connection() as db:
            entries = [{"id":i, **json.loads(data), "version":v} for i,v,data in db.execute(
                "SELECT id,version,payload FROM personal_entries WHERE profile=?", (owner,))]
            labels = {r:json.loads(data) for r,data in db.execute(
                "SELECT report,payload FROM personal_labels WHERE profile=?", (owner,))}
            return {"entries":entries, "labels":labels, "routine":routine(db,owner)}

    @app.put(base+"/entries/{entry_id}")
    def save_visit(request: Request, profile_id: str, entry_id: UUID, body: Entry):
        owner = require_profile(request, profile_id)
        data = body.model_dump_json(exclude={"version"})
        with connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT version,payload FROM personal_entries WHERE profile=? AND id=?", (owner,str(entry_id))).fetchone()
            if row and row[1] == data:
                return {"version":row[0]}
            if (row[0] if row else 0) != body.version:
                raise HTTPException(409, "记录已变化，请保留编辑内容并刷新后核对。")
            db.execute("INSERT OR REPLACE INTO personal_entries VALUES (?,?,?,?)", (owner,str(entry_id),body.version+1,data))
            return {"version":body.version+1}

    @app.put(base+"/reports/{report_id}")
    def classify(request: Request, profile_id: str, report_id: str, body: Label):
        owner = require_profile(request, profile_id)
        with connection() as db:
            saved = db.execute("""INSERT OR REPLACE INTO personal_labels
                SELECT profile_id,report_id,? FROM confirmed_reports WHERE profile_id=? AND report_id=?""",
                (body.model_dump_json(), owner, report_id))
            if not saved.rowcount:
                raise HTTPException(404, "报告不存在。")
            return body

    @app.put(base+"/routine")
    def revise(request: Request, profile_id: str, body: Routine):
        owner = require_profile(request, profile_id)
        with connection() as db:
            db.execute("BEGIN IMMEDIATE")
            active = routine(db,owner)
            if body.version != active["version"]:
                raise HTTPException(409, "整理方式已更新，请刷新后再保存。")
            if body.steps != active["steps"]:
                db.execute("INSERT INTO visit_routines VALUES (?,?,?)", (owner,body.version+1,json.dumps(body.steps)))
            return routine(db, owner)
