"""Local-only examples of review, correction replay and typed visits."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient

from healthvault.ui.controller import HealthVaultUIController
from healthvault.web.api import create_app
from healthvault.web.drafts import Draft
from healthvault.web.extraction import build_natural_preview


HEADER = "项目 缩写 结果 单位 参考值\n"
RAW = HEADER + ("白细胞\nWBC 5 10^9/L 4-9\n红细胞压积\nHCT 38 % 35-45\n"
                "PLT 150 10^9/L 100-300\n血小板计数\nRDW-CV 14 11-\n"
                "RDW-SC 42 I fL 30-5\nP-LCR 22 10.")
FIXED = RAW.replace("14 11-", "14 %").replace("SC 42 I fL 30-5", "SD 42 fL").replace("22 10.", "22 %")
DATE = "\n检查日期：2025-06-03"


class ReviewFlow(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.client = TestClient(create_app(HealthVaultUIController(Path(tmp.name) / "review.sqlite3")))
        self.state = self.client.app.state
        self.addCleanup(self.client.close)
        self.login("owner")

    def login(self, owner):
        user = self.state.auth_store.register("fixture-" + owner, uuid4().hex, user_id=owner)
        token, csrf = self.state.auth_store.create_session(user)
        self.client.cookies.set("hv_session", token)
        self.client.headers.update({"X-CSRF-Token": csrf})

    def start(self, text):
        draft = Draft(token=uuid4().hex, profile_id="owner", source_id=uuid4().hex,
                      report_text=text, original_text=text, input_kind="image", auto_extract=True,
                      processing_status="needs_review")
        self.state.draft_store.save(draft)
        return "/api/drafts/" + draft.token

    def confirm(self, d, remember=False):
        data = {"profile_id": "owner", "report_text": d["report_text"],
                "acknowledged": True, "preview_sha256": d["preview_sha256"],
                "remember_layout": remember}
        result = self.client.post("/api/drafts/" + d["token"] + "/confirm", json=data)
        self.assertEqual(200, result.status_code, result.text[:150])
        return result.json()

    def test_detect_label_before_and_after_without_stealing_neighbours(self):
        p = build_natural_preview("trial", RAW + "\n另一项未识别", {})
        self.assertEqual(["白细胞", "红细胞压积", "血小板计数"], [i["source_label"] for i in p["indicators"]])
        self.assertEqual(["另一项未识别"], [r["evidence"]["quote"] for r in p["other_findings"]])
        self.assertEqual(3, len(p["review_rows"]))
        for item in p["indicators"] + p["review_rows"]:
            edit = item["editor"]
            self.assertTrue(RAW[edit["start"]:].startswith(edit["raw"]))
        self.assertFalse(p["can_confirm"])

    def test_layout_learning_is_opt_in_and_matches_fresh_readings_only(self):
        path = self.start(RAW)
        data = dict(profile_id="owner", report_text=FIXED + DATE, reviewed=False)
        trial = self.client.post(path + "/local-preview", json=data).json()
        self.assertEqual(6, len(trial["indicators"]))
        self.assertEqual(3, sum(i["flag"] == "unknown" for i in trial["indicators"]))
        self.assertFalse(self.state.lab_skill.rules("owner"))
        self.assertEqual(RAW, self.client.get(path + "?profile_id=owner").json()["report_text"])
        data["reviewed"] = True
        preview = self.client.put(path, json=data).json()
        self.assertFalse(self.state.lab_skill.rules("owner"))
        self.assertEqual(3, self.confirm(preview, True)["learned_count"])
        follow = self.start(RAW.replace("14 11-", "19 11-"))
        view = self.client.get(follow + "?profile_id=owner").json()
        rules = view["lab_suggestions"]
        self.assertEqual(3, len(rules))
        self.assertEqual(19, view["review_preview"]["review_rows"][0]["value"])
        self.assertTrue(all(set(r) == {"layout","source","target","unit","abbr","confirmations"} for r in rules))
        other = self.start(RAW.replace("WBC", "RBC"))
        self.assertEqual([], self.client.get(other + "?profile_id=owner").json()["lab_suggestions"])
        conflict = self.start(RAW.replace("14 11-", "14 mmol/L"))
        unsafe = self.client.get(conflict + "?profile_id=owner").json()
        self.assertNotIn("rdw_cv", [r["source"] for r in unsafe["lab_suggestions"]])
        first = "/api/lab-rules/" + rules[0]["layout"] + "/" + rules[0]["source"]
        self.assertEqual(2, len(self.client.delete(first).json()["rules"]))
        self.login("second")
        self.assertEqual([], self.client.get("/api/lab-rules").json()["rules"])
        self.assertEqual(404, self.client.get(follow + "?profile_id=second").status_code)
        self.assertEqual(404, self.client.post(follow + "/local-preview", json={**data,"profile_id":"second"}).status_code)
        self.assertEqual(2, len(self.state.lab_skill.rules("owner")))

    def test_no_learning_without_opt_in_or_when_value_changed(self):
        for i, remember in enumerate([False, True]):
            path = self.start(RAW)
            text = FIXED + DATE.replace("03", "0" + str(i+1))
            if remember:
                text = text.replace("14 %", "16 %")
            preview = self.client.put(path, json={"profile_id":"owner", "report_text":text,"reviewed":True}).json()
            self.confirm(preview, remember)
            self.assertEqual(2 if remember else 0, len(self.state.lab_skill.rules("owner")))

    def test_visit_routine_is_scoped_and_reaches_the_agent_in_saved_order(self):
        from unittest.mock import patch
        from healthvault.agent_runtime import HealthVaultAgentRuntimeConfig, build_healthvault_agent_runtime
        from healthvault.model_config import HealthVaultModelConfig
        from healthvault.runtime_context import RuntimeContext
        from healthvault.web.archive import needs_visit_review
        steps = ["group_sites", "reconcile_labs", "match_advice"]
        path = "/api/profiles/owner/archive/routine"
        self.assertEqual(200, self.client.put(path,json={"version":0, "steps":steps}).status_code)
        self.assertEqual((), self.state.visit_steps("second"))
        self.assertEqual(409, self.client.put(path,json={"version":0, "steps":[]}).status_code)
        self.assertEqual(422, self.client.put(path,json={"version":1, "steps":["custom"]}).status_code)
        self.assertTrue(needs_visit_review("请复盘 2025 年的报告"))
        self.assertTrue(needs_visit_review("准备去口腔科复诊"))
        self.assertTrue(needs_visit_review("我准备去医院复诊。以下为本人记录。不要推断是同一病灶。"))
        self.assertFalse(needs_visit_review("不用帮我准备复诊材料，只说最近一次。"))
        self.assertFalse(needs_visit_review("请只查上一次白细胞"))
        self.assertFalse(needs_visit_review("不要年度复盘"))
        db = self.state.controller.record_repository.database_path
        with patch("healthvault.agent_runtime.Agent") as stub:
            for requested in [True, False]:
                runtime = build_healthvault_agent_runtime(HealthVaultAgentRuntimeConfig(
                    context=RuntimeContext("owner",uuid4().hex), database_path=db,
                    model_config=HealthVaultModelConfig("openai-compatible","synthetic-model","https://invalid.local/v1","synthetic-key"),
                    skill_root=Path(__file__).resolve().parents[2] / ".bear" / "skills",
                    skill_names=("HealthVault-Task-Execution",), evolution_root=db.parent/"trace",
                    visit_steps=self.state.visit_steps("owner") if requested else None))
                try:
                    prompt = stub.call_args.kwargs["custom_system_prompt"]
                    self.assertEqual(requested, " → ".join(steps) in prompt)
                    self.assertEqual(requested, "HealthVault-Visit-Review" in prompt)
                    self.assertEqual(2 if requested else 1,len(runtime.manifest["project_skills"]))
                    self.assertFalse(runtime.manifest["confirmation_tool_enabled"])
                finally:
                    runtime.components.knowledge_repository.close()
        self.assertEqual(200, self.client.put(path,json={"version":1, "steps":[]}).status_code)
        self.assertEqual((),self.state.visit_steps("owner"))

    def test_text_roundtrip_and_incomplete_input(self):
        texts = ["就诊日期：2025-03-15\n门诊诊断：龋齿\n医嘱：复诊时带片",
                 "检查时间：2025-04-16 10:30\n超声所见：甲状腺右叶可见结节 4×3 mm，边界清晰",
                 "报告日期：2025-06-01\n空腹血糖 5.1 mmol/L 3.9-6.1\n复查计划：3个月后复查",
                 "门诊日期：2025-07-03\n医生批注：下次带既往检查资料"]
        for n, text in enumerate(texts):
            d = self.client.post("/api/drafts/text", json={
                "profile_id":"owner", "source_id":"written-"+str(n),"report_text":text}).json()
            self.assertTrue(d["preview"]["can_confirm"], d["preview"]["issues"])
            self.confirm(d)
        timeline = self.client.get("/api/profiles/owner/timeline").json()
        self.assertEqual(len(texts),timeline["report_count"])
        self.assertEqual(1, timeline["indicator_count"])
        for text in ["门诊诊断：\n缺字待核对", "超声所见： 超声特征：", "就诊日期：2025-07-05\n主诉：检查后复诊"]:
            self.assertFalse(build_natural_preview("trial", text, {})["can_confirm"])
