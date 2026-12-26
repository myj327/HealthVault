"""Per-profile, opt-in CBC correction skill. Never apply a correction silently."""
import hashlib
import re
import sqlite3
from contextlib import closing

from healthvault.domain.reports import INDICATOR_CATALOG
from healthvault.web.lab_grid import blood_table


def _pattern(draft):
    """Match the table header, column order and ambiguous abbreviations, never values."""
    if draft.input_kind not in {"image", "pdf"} or not draft.original_text:
        return "", {}
    original = draft.original_text
    valid, partial = blood_table(original, draft.ocr_blocks, original, draft.source_id)
    if not partial:
        return "", {}
    rows = sorted(valid + partial, key=lambda r: r["editor"]["start"])
    abbrs = [r["editor"]["abbr"] for r in rows]
    header = next((re.sub(r"[^项目缩写结果单位参考值范围]", "", line)
                   for line in original.splitlines() if "结果" in line and "单位" in line), "")
    if not header or len(set(abbrs)) != len(abbrs) or len(rows) < 3:
        return "", {}
    signature = hashlib.sha256("|".join([header, *abbrs]).encode()).hexdigest()
    # Only a missing unit or a narrow known transcription ambiguity is eligible.
    def eligible(row):
        if row["editor"].get("uncertain_tail") or row["editor"].get("observed_abbr"):
            return False
        raw = row["editor"]["raw"]
        rest = raw[raw.index(row["editor"]["value"])+len(row["editor"]["value"]):]
        if row["code"] == "RDW-SC":
            return bool(re.fullmatch(r"[\sI|]*fL[\s\d.\-–]*", rest, re.I))
        return bool(re.fullmatch(r"[\s\d.\-–↑↓]*", rest))
    return signature, {r["code"]: r for r in partial if eligible(r)}


class LabReviewSkill:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS lab_rules (
                profile TEXT NOT NULL, layout TEXT NOT NULL, source TEXT NOT NULL,
                target TEXT NOT NULL, abbr TEXT NOT NULL, unit TEXT NOT NULL,
                confirmations INTEGER NOT NULL, PRIMARY KEY(profile, layout, source))""")

    def learn(self, draft):
        if not draft.ocr_reviewed or draft.processing_status != "confirmed":
            return 0
        layout, errors = _pattern(draft)
        preview = (draft.preview_state or {}).get("preview", {})
        if not errors or not preview.get("can_confirm"):
            return 0
        count = 0
        with closing(sqlite3.connect(self.path)) as db, db:
            for code, before in errors.items():
                target = "rdw_sd" if code == "RDW-SC" else code
                corrected = [r for r in preview["indicators"] if r["code"] == target and r.get("editor")]
                if len(corrected) != 1:
                    continue
                row = corrected[0]
                if (row["value"] != before["value"] or row["unit"] != INDICATOR_CATALOG[target].unit
                        or row["editor"]["abbr"] != ("RDW-SD" if code == "RDW-SC" else before["editor"]["abbr"])):
                    continue
                db.execute("""INSERT INTO lab_rules VALUES (?,?,?,?,?,?,1)
                        ON CONFLICT(profile,layout,source) DO UPDATE SET
                        confirmations=confirmations+1""",
                           (draft.profile_id, layout, code, target, row["editor"]["abbr"], row["unit"]))
                count += 1
        return count

    def rules(self, profile):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return [dict(r) for r in db.execute(
                "SELECT layout,source,target,abbr,unit,confirmations FROM lab_rules WHERE profile=? ORDER BY layout,source",
                (profile,))]

    def suggest(self, draft, preview):
        if draft.archived_at or draft.processing_status == "confirmed":
            return []
        rules = self.rules(draft.profile_id)
        if not rules or not preview or not preview.get("review_rows"):
            return []
        layout, errors = _pattern(draft)
        suggestions = []
        for rule in rules:
            row = errors.get(rule["source"])
            if not row or rule["layout"] != layout:
                continue
            matches = [r for r in preview["review_rows"] if r["code"] == row["code"]]
            if (len(matches) != 1 or matches[0].get("editor", {}).get("uncertain_tail", True)
                    or matches[0]["editor"]["raw"] != row["editor"]["raw"]):
                continue
            if any(r["code"] == rule["target"] for r in preview["indicators"]):
                continue
            suggestions.append(rule)
        return suggestions

    def forget(self, profile, layout, source):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM lab_rules WHERE profile=? AND layout=? AND source=?", (profile, layout, source))
