"""Read-only timeline query for confirmed health records."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from healthvault.domain.records import (
    ConfirmationIssue,
    TimelineQueryResult,
)
from healthvault.repositories.health_records import HealthRecordRepository
from healthvault.domain.reports import INDICATOR_CATALOG, normalize_indicator_code


def _invalid(code: str, message: str) -> TimelineQueryResult:
    return TimelineQueryResult(
        status="invalid_request",
        report_count=0,
        indicator_count=0,
        timeline=(),
        issues=[ConfirmationIssue(code, message).to_dict()],
    )


def query_health_timeline(
    tool_input: Any,
    repository: HealthRecordRepository,
) -> TimelineQueryResult:
    """Validate one exact profile identifier and return its stored timeline."""
    if not isinstance(tool_input, dict):
        return _invalid("invalid_request", "Tool input must be an object.")
    if "profile_id" not in tool_input:
        return _invalid(
            "missing_required_field",
            "Missing required field: profile_id.",
        )
    profile_id = tool_input["profile_id"]
    if not isinstance(profile_id, str) or not profile_id.strip():
        return _invalid(
            "invalid_profile_id",
            "profile_id must be a non-empty string.",
        )

    mode = tool_input.get("mode", "full")
    if mode not in ("full", "discovery"):
        return _invalid("invalid_mode", "Use full or discovery mode.")
    months = tool_input.get("months")
    if "months" in tool_input:
        if (not isinstance(months, list) or not months
                or any(not isinstance(month, str)
                       or not re.fullmatch(r"(?!0000)[0-9]{4}-(0[1-9]|1[0-2])", month)
                       for month in months)):
            return _invalid("invalid_months", "Provide a non-empty list of YYYY-MM months.")
        months = set(months)

    code = tool_input.get('indicator_code')
    if code is not None:
        if not isinstance(code, str) or not code.strip():
            return _invalid('invalid_indicator_code', 'indicator_code must be a non-empty string.')
        code = normalize_indicator_code(code)
        if code not in INDICATOR_CATALOG:
            return _invalid('invalid_indicator_code', 'Use a code from the tool schema. '
                            'Call query_health_timeline without indicator_code to see available records; '
                            'do not guess the glucose type.')
    timeline = repository.list_timeline(profile_id)
    if months:
        timeline = tuple(report for report in timeline if report.report_date[:7] in months)
    if mode == "discovery":
        timeline = tuple(report for report in timeline if report.indicators)
    if code is not None:
        timeline = tuple(replace(report, indicators=tuple(i for i in report.indicators if i.code == code),
                                 clinical_items=(), imaging_findings=())
                         for report in timeline if any(i.code == code for i in report.indicators))
    report_count = len(timeline)
    indicator_count = sum(len(report.indicators) for report in timeline)
    clinical_item_count = sum(len(report.clinical_items) for report in timeline)
    return TimelineQueryResult(
        status="ok" if timeline else "empty",
        profile_id=profile_id,
        indicator_code=code,
        report_count=report_count,
        indicator_count=indicator_count,
        clinical_item_count=clinical_item_count,
        timeline=timeline,
        issues=[],
        mode=mode,
    )
