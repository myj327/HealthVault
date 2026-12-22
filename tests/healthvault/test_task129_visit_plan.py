"""Synthetic, offline checks for visit preparation and timeline discovery."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from healthvault.application.citation_policy import recommended_record_citation_ids
from healthvault.application.compare_health_indicators import compare_health_indicators
from healthvault.application.confirm_health_records import confirm_health_records
from healthvault.application.query_health_timeline import query_health_timeline
from healthvault.application.tool_evidence import tool_evidence
from healthvault.application.visit_plan import build_visit_plan
from healthvault.infrastructure.sqlite_health_records import SQLiteHealthRecordRepository
from healthvault.tools.query_health_timeline import build_query_health_timeline_handler
from tests.healthvault.test_compare_health_indicators import RecordingRepository, make_indicator, make_report


def save(repository, report_id, day, value, notes="", owner="synthetic"):
    text = (f"report_id: {report_id}\nreport_date: {day}\nfacility: Synthetic Clinic\n"
            f"result|fasting_glucose|{value}|mmol/L|3.9|6.1\n{notes}")
    outcome = confirm_health_records({
        "profile_id": owner, "source_id": "source-" + report_id, "report_text": text,
        "user_confirmed": True, "expected_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }, repository)
    if not outcome.confirmed:
        raise AssertionError(outcome)


class VisitPlanTests(unittest.TestCase):
    def test_plan_and_measurement_are_separate_sources_only_in_full_timeline(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = SQLiteHealthRecordRepository(Path(folder) / "synthetic.sqlite3")
            save(repo, "first", "2024-03-15", 5.9, "复诊计划：3个月后复查空腹血糖")
            save(repo, "later", "2024-07-01", 5.7)
            def timeline(**kw):
                return query_health_timeline({"profile_id": "synthetic", **kw}, repo).to_dict()
            full = timeline()
            ref = full["timeline"][0]["clinical_items"][0]["citation_id"]
            self.assertIn(ref, recommended_record_citation_ids("query_health_timeline", full, "哪次复查空腹血糖？"))
            sources = {s["citation_id"]: s for s in tool_evidence("query_health_timeline", full)}
            self.assertIn("3个月后复查", sources[ref]["original_quote"])
            self.assertIn("5.7", sources["REC:later:fasting_glucose"]["original_quote"])
            self.assertNotIn(ref, timeline(indicator_code="fasting_glucose")["available_citation_ids"])
            self.assertEqual([], timeline(mode="discovery")["available_citation_ids"])

    def test_all_three_same_year_and_two_same_day_are_preserved(self):
        repo = RecordingRepository([
            make_report(key, day, [make_indicator("fasting_glucose", number)])
            for key, day, number in [("c","2026-07-01",5.8), ("a","2026-01-03",5.1), ("b","2026-07-01",6.2)]
        ])
        result = build_visit_plan("synthetic", repo)
        self.assertEqual(["a", "b", "c"], [r["report_id"] for r in result["observations"]])
        self.assertFalse(result["changes"])
        self.assertTrue(result["gaps"])

    def test_cross_report_endpoints_and_later_same_test_are_account_scoped(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = SQLiteHealthRecordRepository(Path(folder) / "synthetic.sqlite3")
            save(repo, "first", "2023-03-15", 5.9, "复诊计划：3个月后复查空腹血糖")
            save(repo, "early", "2023-03-16", 5.7)
            save(repo, "later", "2023-06-15", 5.6)
            save(repo, "other", "2024-08-21", 4.8, owner="other")
            plan = build_visit_plan("synthetic", repo)
            self.assertEqual(3, plan["report_count"])
            change, = plan["changes"]
            self.assertEqual(-0.3, change["absolute_change"])
            for side, name in [("earliest", "first"), ("latest", "later")]:
                self.assertEqual(name, change[side]["report_id"])
                self.assertEqual("source-" + name, change[side]["evidence"]["source_id"])
            check, = plan["followups"]
            self.assertEqual(("candidate", "2023-06-15"), (check["status"], check["due_date"]))
            self.assertEqual(["later"], [item["report_id"] for item in check["matches"]])
            self.assertIn(check["text"], check["evidence"]["quote"])
            self.assertTrue(plan["questions"])
            self.assertEqual("empty", build_visit_plan("empty", repo)["status"])

    def test_ambiguous_negative_and_unmatched_plans_never_imply_completion(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = SQLiteHealthRecordRepository(Path(folder) / "synthetic.sqlite3")
            notes = "\n".join("复查计划：" + text for text in [
                "2025-07-01复查血糖", "无需复查空腹血糖", "复查空腹血糖和血红蛋白",
                "2025-01-01复查空腹血糖", "2025-07-01复查HbA1c"])
            save(repo, "start", "2025-04-01", 5.2, notes)
            save(repo, "end", "2025-08-22", 5.5)
            rows = build_visit_plan("synthetic", repo)["followups"]
            self.assertEqual(["needs_review"] * 4 + ["no_record"], [row["status"] for row in rows])
            self.assertTrue(all(not row["matches"] for row in rows))

    def test_incompatible_units_sparse_history_and_same_day_conflicts_are_gaps(self):
        repo = RecordingRepository([
            make_report("one", "2025-01-01", [make_indicator("fasting_glucose", 5.7),
                                                make_indicator("hba1c", 5.8, "%"), make_indicator("alt", 19, "U/L")]),
            make_report("two", "2025-01-01", [make_indicator("fasting_glucose", 5.4)]),
            make_report("last", "2026-01-01", [make_indicator("fasting_glucose", 5.9),
                                                 make_indicator("hba1c", 41, "mmol/mol")]),
        ])
        plan = build_visit_plan("synthetic", repo)
        self.assertEqual(([], 3), (plan["changes"], len(plan["gaps"])))
        self.assertEqual(["synthetic"], repo.queries)


def discovery_fixture():
    dates = ("2019-06-18", "2022-03-08", "2022-10-17", "2024-05-24", "2026-07-11")
    tests = [("fasting_glucose", 5.6), ("hba1c", 5.8), ("hdl_cholesterol", 1.3),
             ("ldl_cholesterol", 2.4), ("triglycerides", 1.2)]
    return RecordingRepository([
        make_report(f"sample-{i}", day, [make_indicator(code, value, "%" if code == "hba1c" else "mmol/L")
                                        for code, value in tests]) for i, day in enumerate(dates)
    ])


class TimelineDiscoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_month_discovery_reduces_payload_and_preserves_exact_endpoint_lookup(self):
        repo = discovery_fixture()
        handler = build_query_health_timeline_handler(repo)
        owner = {"profile_id": "synthetic"}
        original = await handler(owner)
        compact = await handler({**owner, "mode": "discovery", "months": ["2022-03", "2022-10"]})
        self.assertLess(len(compact.encode()), len(original.encode()))
        payload = json.loads(compact)
        self.assertEqual([], payload["available_citation_ids"])
        self.assertEqual([], recommended_record_citation_ids("query_health_timeline", payload, "比较血糖"))
        self.assertEqual([], tool_evidence("query_health_timeline", payload))
        a, b = payload["timeline"]
        self.assertEqual(("2022-03-08", "2022-10-17"), (a["report_date"], b["report_date"]))
        for report in (a, b):
            self.assertEqual({"report_date", "indicators"}, set(report))
            self.assertEqual(5, len(report["indicators"]))
            for item in report["indicators"]:
                self.assertEqual({"code", "display_name", "unit"}, set(item))
        comparison = compare_health_indicators(
            {**owner, "start_date": a["report_date"], "end_date": b["report_date"],
             "indicator_code": a["indicators"][0]["code"]}, repo).to_dict()
        self.assertEqual(["REC:sample-1:fasting_glucose", "REC:sample-2:fasting_glucose"],
                         comparison["recommended_citation_ids"])

    def test_filters_do_not_expand_scope_and_invalid_input_never_reads(self):
        repo = discovery_fixture()
        owner = {"profile_id": "synthetic"}
        for options in [{"mode": "other"}, {"months": []}, {"months": ["2022-13"]},
                        {"months": ["2022-01", None]}, {"months": "2022-01"}]:
            self.assertEqual("invalid_request", query_health_timeline({**owner, **options}, repo).status)
        self.assertFalse(repo.queries)
        result = query_health_timeline({**owner, "months": ["2022-10"], "indicator_code": "hba1c"}, repo)
        self.assertEqual(["REC:sample-2:hba1c"], result.to_dict()["available_citation_ids"])
        missing = query_health_timeline({**owner, "mode": "discovery", "months": ["2023-10"]}, repo)
        self.assertEqual("empty", missing.status)
