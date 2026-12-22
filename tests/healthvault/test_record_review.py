"""Small API contracts. No account, upload, clinical case or model service is required."""
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
from healthvault.ui.controller import HealthVaultUIController
from healthvault.web.api import create_app
from healthvault.web.extraction import build_natural_preview


class GridContracts(unittest.TestCase):
    # Numeric result region of a published instrument display, stripped of all identifiers.
    text = "Items\nItem Data Unit\nRBC 2.80 10A12/L\nHGB 91 g/L HCT 26.9 %\nMCV 96.1 fL\nMCH 32.5 pg\nMCHC 338 g/L"

    def test_layout_does_not_guess_unit_or_date(self):
        preview = build_natural_preview("test", self.text, {})
        self.assertEqual(5, len(preview["indicators"]))
        self.assertEqual(["red_blood_cells"],[r["code"] for r in preview["review_rows"]])
        self.assertEqual("unknown",preview["indicators"][0]["flag"])
        self.assertFalse(preview["can_confirm"])
        self.assertIn("missing_report_date",[p["code"] for p in preview["issues"]])

    def test_does_not_promote_a_reference_limit_to_a_result(self):
        preview = build_natural_preview("test", self.text.replace("91 g/L","100-200"),{})
        self.assertNotIn("hemoglobin",[i["code"] for i in preview["indicators"]+preview["review_rows"]])

    def test_foreign_limits_on_same_line_never_supply_a_range(self):
        for suffix in ("GLU 6.8 4.0-6.0","4.7 3.0-6.0"):
            p = build_natural_preview("test",self.text.replace("91 g/L","91 g/L "+suffix),{})
            hgb = next(a for a in p["indicators"] if a["code"]=="hemoglobin")
            self.assertEqual("unknown",hgb["flag"])

    def test_superscript_is_not_counted_twice(self):
        p=build_natural_preview("test",self.text.replace("10A12/L","10¹²/L 3.0-4.5"),{})
        self.assertFalse(p["review_rows"])
        self.assertEqual(6,len(p["indicators"]))

    def test_negative_assertions_after_the_name_are_retained(self):
        p=build_natural_preview("test","甲状腺结节未探及，右侧颈动脉斑块未检出",{})
        self.assertEqual(["未见","未见"],[r["state"] for r in p["imaging_findings"]])

    def test_truncated_upper_limit_stays_unknown_even_after_edits(self):
        raw = self.text.replace("HGB 91 g/L","MCV 96.1 fL 80-100  HGB 91 g/L 80-1000")
        region = dict(span_end=raw.index("80-1000")+7,polygon=[[0,1],[999,1],[999,2],[0,2]],page_width=1000,page_height=100)
        p = build_natural_preview("test",raw.replace("96.1","96.2",1),{},blocks=[region],original_text=raw)
        row = next(a for a in p["indicators"] if a["code"]=="hemoglobin")
        self.assertEqual((None,"unknown"),(row["reference_range"]["upper"],row["flag"]))


class ArchiveContracts(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.client = TestClient(create_app(HealthVaultUIController(Path(directory.name)/"records.sqlite3")))
        self.addCleanup(self.client.close)
        self.login("owner")
        self.base = "/api/profiles/owner/archive"

    def login(self,owner):
        store = self.client.app.state.auth_store
        user = store.register("fixture-"+owner,uuid4().hex,user_id=owner)
        token, csrf = store.create_session(user)
        self.client.cookies.set("hv_session",token)
        self.client.headers.update({"X-CSRF-Token":csrf})

    def test_manual_isolation_retries_and_edits(self):
        data = dict(department="口腔科",kind="门诊病历",date_of_visit="2025-01-10",notes="记录",advice="转述",version=0)
        path = self.base+"/entries/"+str(uuid4())
        for _ in range(2):
            self.assertEqual({"version":1},self.client.put(path,json=data).json())
        self.assertEqual(409,self.client.put(path,json={**data,"notes":"修改"}).status_code)
        self.assertEqual(1,len(self.client.get(self.base).json()["entries"]))
        self.assertEqual(0,self.client.get("/api/profiles/owner/timeline").json()["report_count"])
        self.login("second")
        self.assertEqual(404,self.client.get(self.base).status_code)
        self.assertFalse(self.client.get("/api/profiles/second/archive").json()["entries"])

    def test_findings_and_report_label_round_trip(self):
        raw="检查日期：2025-01-10\n左侧颈动脉未见斑块；右侧颈动脉见斑块 4×2 mm，形态不规则\n甲状腺右叶可见多发结节，分别约4mm及6mm"
        draft=self.client.post("/api/drafts/text",json={"profile_id":"owner","source_id":"test","report_text":raw}).json()
        self.assertTrue(draft["preview"]["can_confirm"])
        self.assertEqual(200,self.client.post("/api/drafts/"+draft["token"]+"/confirm", json={
            "profile_id":"owner","report_text":raw,"acknowledged":True,"preview_sha256":draft["preview_sha256"]}).status_code)
        report=self.client.get("/api/profiles/owner/timeline").json()["timeline"][0]
        findings={f["state"]:f for f in report["imaging_findings"]}
        self.assertEqual([],findings["未见"]["dimensions_mm"])
        self.assertEqual("right",findings["有"]["laterality"])
        self.assertEqual("形态不规则",findings["有"]["shape"])
        self.assertIn("待核对",findings)
        report_id=report["report_id"]
        label={"department":"血管外科","kind":"影像报告"}
        self.assertEqual(404,self.client.put(self.base+"/reports/unknown",json=label).status_code)
        self.assertEqual(200,self.client.put(self.base+"/reports/"+report_id,json=label).status_code)
        self.assertEqual(label,self.client.get(self.base).json()["labels"][report_id])
        self.assertEqual(raw,self.client.get("/api/profiles/owner/reports/"+report_id).json()["original_text"])

    def test_routine_allowlist_previous_version_and_wrong_user(self):
        url=self.base+"/routine"
        self.assertEqual(422,self.client.put(url,json={"version":0,"steps":["diagnose"]}).status_code)
        self.assertEqual(422,self.client.put(url,json={"version":0,"steps":["group_sites"],"notes":"deny"}).status_code)
        steps=["match_advice","group_sites"]
        self.assertEqual(1,self.client.put(url,json={"version":0,"steps":steps}).json()["version"])
        self.assertEqual(409,self.client.put(url,json={"version":0,"steps":[]}).status_code)
        updated=self.client.put(url,json={"version":1,"steps":[]}).json()
        self.assertEqual(steps,updated["previous"])
        self.login("second")
        self.assertEqual(404,self.client.put(url,json={"version":2,"steps":steps}).status_code)
        self.assertEqual(0,self.client.get("/api/profiles/second/archive").json()["routine"]["version"])
