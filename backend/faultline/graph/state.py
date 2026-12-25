"""LangGraph StateGraph schemas with deterministic parallel-safe reducers."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def _merge_usage(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Deterministic additive reducer for UsageStats dicts across parallel branches."""
    if not left:
        return dict(right or {})
    if not right:
        return dict(left)
    cost = None
    if left.get("estimated_cost_usd") is not None or right.get("estimated_cost_usd") is not None:
        cost = round(
            float(left.get("estimated_cost_usd") or 0.0)
            + float(right.get("estimated_cost_usd") or 0.0),
            6,
        )
    return {
        "input_tokens": int(left.get("input_tokens", 0)) + int(right.get("input_tokens", 0)),
        "output_tokens": int(left.get("output_tokens", 0)) + int(right.get("output_tokens", 0)),
        "total_tokens": int(left.get("total_tokens", 0)) + int(right.get("total_tokens", 0)),
        "llm_calls": int(left.get("llm_calls", 0)) + int(right.get("llm_calls", 0)),
        "tool_calls": int(left.get("tool_calls", 0)) + int(right.get("tool_calls", 0)),
        "estimated_cost_usd": cost,
        "is_fixture": bool(left.get("is_fixture", False) or right.get("is_fixture", False)),
        "model_id": right.get("model_id") or left.get("model_id", ""),
    }


def _merge_node_statuses(left: dict[str, str], right: dict[str, str]) -> dict[str, str]:
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class FaultLineState(TypedDict):
    """Serializable LangGraph state persisted in SQLite checkpoints."""

    run_id: str
    thread_id: str
    case_id: str
    case_summary: dict[str, Any]
    candidate_indicators: list[str]

    round_num: int
    max_reinvestigations: int
    reinvestigate_targets: list[str]
    reinvestigate_focus: str

    planner_record: dict[str, Any] | None
    worker_reports: Annotated[list[dict[str, Any]], operator.add]
    evidence_records: Annotated[list[dict[str, Any]], operator.add]
    validation_report: dict[str, Any] | None
    verdict: dict[str, Any] | None

    node_statuses: Annotated[dict[str, str], _merge_node_statuses]
    execution_log: Annotated[list[dict[str, Any]], operator.add]
    usage: Annotated[dict[str, Any], _merge_usage]
    terminal_error: str | None


class WorkerTaskInput(TypedDict):
    """Payload dispatched to a single parallel worker via LangGraph Send."""

    run_id: str
    thread_id: str
    case_id: str
    case_summary: dict[str, Any]
    directive: dict[str, Any]
    round_num: int
    reinvestigate_focus: str
