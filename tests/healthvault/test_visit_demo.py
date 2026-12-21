"""The public demo contains only these synthetic reports and derived API results."""
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from healthvault.ui.controller import HealthVaultUIController
from healthvault.web.api import create_app

SNAPSHOT = Path(__file__).resolve().parents[2] / "web-ui" / "src" / "demoRecords.json"
REPORTS = [
    ("2024-05-20", 5.4, 5.5, 3.1, "复诊计划：2025年5月10日复查空腹血糖"),
    ("2025-06-18", 6.5, 5.9, 2.8, ""),
    ("2026-07-11", 5.9, 5.7, 2.6, "复诊计划：2027年1月11日复查糖化血红蛋白"),
]


class VisitDemoTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.controller = HealthVaultUIController(Path(folder.name) / "visits.sqlite3")
        self.client = TestClient(create_app(self.controller))
        self.addCleanup(self.client.close)

    def login(self):
        auth = self.client.app.state.auth_store
        user = auth.register("demo-synthetic", "synthetic-example-123", user_id="demo")
        token, _ = auth.create_session(user)
        self.client.cookies.set("hv_session", token)

    def snapshot(self):
        self.login()
        records = []
        for date, glucose, a1c, ldl, plan in REPORTS:
            report_id = "SYN-" + date[:4]
            raw = "\n".join(filter(None, [
                f"report_id: {report_id}", f"report_date: {date}", "facility: 青禾体检中心（合成）",
                f"result|fasting_glucose|{glucose}|mmol/L|3.9|6.1",
                f"result|hba1c|{a1c}|%|4.0|6.0",
                f"result|ldl_cholesterol|{ldl}|mmol/L|0.0|3.4", plan,
            ]))
            preview = self.controller.preview_report(report_id, raw)
            saved = self.controller.confirm_preview(profile_id="demo", preview_state=preview,
                current_source_id=report_id, current_report_text=raw)
            self.assertTrue(saved.get("confirmed"), saved)
            records.append(dict(id=report_id, date=date, text=raw))
        response = self.client.get("/api/profiles/demo/visit-plan")
        self.assertEqual(response.status_code, 200)
        return {"records": records, "plan": response.json()}

    def test_demo_matches_current_service(self):
        self.assertEqual(self.snapshot(), json.loads(SNAPSHOT.read_text(encoding="utf-8")))

    def test_plan_requires_authenticated_owner(self):
        self.assertEqual(self.client.get("/api/profiles/demo/visit-plan").status_code, 401)
        self.login()
        self.assertEqual(self.client.get("/api/profiles/other/visit-plan").status_code, 404)
        self.assertEqual(self.client.get("/api/profiles/demo/visit-plan").json()["report_count"], 0)

    def test_fixture_has_both_followup_cases_and_resolvable_evidence(self):
        data = self.snapshot()
        self.assertEqual({item["status"] for item in data["plan"]["followups"]}, {"candidate", "no_record"})
        self.assertEqual(len(data["plan"]["changes"]), 3)
        index = {record["id"]: record["text"] for record in data["records"]}
        for change in data["plan"]["changes"]:
            for end in ("earliest", "latest"):
                point = change[end]
                self.assertIn(point["evidence"]["quote"], index[point["report_id"]])
