"""Read-only visit preparation from one snapshot of the owner's confirmed reports."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from healthvault.application.compare_health_indicators import _rounded_change
from healthvault.application.query_health_timeline import query_health_timeline
from healthvault.domain.reports import INDICATOR_CATALOG, normalize_indicator_code
from healthvault.repositories.health_records import HealthRecordRepository


def _plan_indicator(plan: dict) -> str | None:
    """Accept one explicit test, never a substring of a negative or compound plan."""
    text = plan["original_text"]
    if plan["date_status"] == "normalized" and plan["date_original"]:
        text = text.replace(plan["date_original"], "", 1)
    text = re.sub(r"[\s，。,:：;；]+", "", text)
    text = re.sub(r"^(?:建议|请)?(?:于|在)?(?:门诊)?(?:复查|复测|复检|随访|复诊)?", "", text)
    code = normalize_indicator_code(re.sub(r"(?:复查|复测|复检)$", "", text))
    return code if code in INDICATOR_CATALOG else None


def _followup(report: dict, plan: dict, observations: dict[str, list[dict]]) -> dict:
    code = _plan_indicator(plan)
    due = plan["normalized_date"] if plan["date_status"] == "normalized" else None
    candidates = []
    # An older result, including another test on the plan date, cannot establish a later visit.
    if code is None or (due is not None and due <= report["report_date"]):
        status = "needs_review"
    else:
        candidates = [point for point in observations.get(code, ())
                      if point["report_date"] > report["report_date"]
                      and (due is None or point["report_date"] >= due)]
        status = "candidate" if candidates else "no_record"
    return {
        "key": plan["clinical_item_id"], "code": code, "confirmed_report_id": None,
        "text": plan["original_text"], "report_id": report["report_id"],
        "report_date": report["report_date"], "due_date": due, "evidence": plan["evidence"],
        "status": status, "matches": candidates,
    }


def build_visit_plan(profile_id: str, repository: HealthRecordRepository) -> dict[str, Any]:
    """Assemble changes, possible follow-ups and questions without deciding compliance."""
    result = query_health_timeline({"profile_id": profile_id}, repository)
    if result.status == "invalid_request":
        raise ValueError("Invalid profile identifier")
    observations = defaultdict(list)
    plans, history = [], []
    for row in sorted(result.timeline, key=lambda item: (item.report_date, item.report_id)):
        report = row.to_dict()
        for item in report["indicators"]:
            point = {
                "report_id": row.report_id, "report_date": row.report_date, "code": item["code"],
                "display_name": item["display_name"], "unit": item["unit"],
                "value": item["value"], "evidence": item["evidence"],
            }
            observations[item["code"]].append(point)
            history.append({**point, "facility": report["facility"], "flag": item["flag"],
                            "reference_range": item["reference_range"]})
        for plan in report["clinical_items"]:
            if (plan["kind"] == "follow_up_plan" and plan["recorded_by_provider"]
                    and plan["confirmation_status"] == "confirmed"):
                plans.append((report, plan))

    changes, gaps, questions = [], [], []
    for code, points in observations.items():
        first, last = points[0], points[-1]
        name = first["display_name"]
        if len(points) < 2:
            gaps.append(f"{name}仅有 {first['report_date']} 一次记录，暂不能比较。")
        elif len({point["unit"] for point in points}) != 1:
            gaps.append(f"{name}的报告单位不同，未计算差值。")
        elif (first["report_date"] == points[1]["report_date"]
              or last["report_date"] == points[-2]["report_date"]):
            gaps.append(f"{name}的首日或末日有多条记录，请核对原报告后选择。")
        else:
            changes.append({
                "code": code, "display_name": name, "unit": first["unit"],
                "earliest": first, "latest": last,
                "absolute_change": _rounded_change(first["value"], last["value"]),
            })

    followups = [_followup(report, plan, observations) for report, plan in plans]
    if changes:
        names = "、".join(item["display_name"] for item in changes[:3])
        questions.append(f"比较{names}的历次结果时，还需要核对哪些检查条件？")
    if followups:
        questions.append("原报告中的复查安排和后续检查能对应上吗？还需要补带哪些资料？")
    if gaps:
        questions.append("对于暂时无法比较的项目，我需要补充哪些日期或单位信息？")
    if not observations:
        gaps.append("尚无可供比较的已确认数值记录。")
    return {"status": result.status, "report_count": result.report_count, "observations": history,
            "changes": changes, "followups": followups, "gaps": gaps, "questions": questions}
