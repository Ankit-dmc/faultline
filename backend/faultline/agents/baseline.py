"""Single-agent baseline using all three telemetry modalities on the same model/budget."""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from typing import Optional

from faultline.agents.validator import is_valid_candidate
from faultline.config import Settings
from faultline.providers.base import LLMProvider
from faultline.schemas import (
    FailureInjectionConfig,
    JudgeVerdict,
    RunEvent,
    RunSummary,
    UsageStats,
    utc_now_iso,
)
from faultline.telemetry.blind_toolkit import BlindCaseToolkit


async def run_single_agent_baseline(
    case_dir: Path,
    provider: LLMProvider,
    settings: Settings,
    run_id: Optional[str] = None,
) -> RunSummary:
    """Execute a fair single-agent baseline over the same blind telemetry tools."""
    run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
    thread_id = f"thread-{run_id}"
    started_at = utc_now_iso()
    t0 = time.perf_counter()

    toolkit = BlindCaseToolkit(
        case_dir=case_dir,
        worker_role="baseline",
        round_num=1,
        attempt=1,
        max_calls=min(16, settings.max_tool_calls_per_run),
    )
    summary = toolkit.summary()
    candidate_services = set(summary.candidate_services)
    candidate_indicators = {c.lower() for c in toolkit.task.get("candidate_indicators", [])}

    events: list[RunEvent] = [
        RunEvent(
            seq=1,
            run_id=run_id,
            thread_id=thread_id,
            node="baseline",
            event_type="run_started",
            status="running",
            message=f"Single-agent baseline started on {summary.case_id}",
        )
    ]

    avail = set(summary.available_modalities)
    planned_calls: list[tuple[str, dict]] = [("describe_case", {})]
    if "metrics" in avail:
        planned_calls.append(("rank_anomalies", {"modality": "metrics", "top_k": 20}))
    if "logts" in avail:
        planned_calls.append(("rank_anomalies", {"modality": "logs", "top_k": 20}))
    if "logs" in avail:
        planned_calls.append(
            ("search_logs", {"pattern": "error|exception|fail|timeout|refused", "limit": 20})
        )
    if "traces" in avail:
        planned_calls.append(("call_graph", {}))
        planned_calls.append(("trace_summary", {"top_k": 20}))
    if "tracets_lat" in avail:
        planned_calls.append(("rank_anomalies", {"modality": "trace_latency", "top_k": 20}))
    if "tracets_err" in avail:
        planned_calls.append(("rank_anomalies", {"modality": "trace_errors", "top_k": 20}))

    for tool_name, args in planned_calls:
        ev = await asyncio.to_thread(toolkit.call_tool, tool_name, args)
        events.append(
            RunEvent(
                seq=len(events) + 1,
                run_id=run_id,
                thread_id=thread_id,
                monotonic_ms=round((time.perf_counter() - t0) * 1000, 2),
                node="baseline",
                event_type="tool_called",
                status="running",
                message=f"baseline: {tool_name} -> {ev.evidence_id}",
                details={"evidence_id": ev.evidence_id, "tool": tool_name, "ok": ev.ok},
            )
        )

    # Drill into two metric suspects; local AI also checks one trace suspect directly.
    extra_calls: list[tuple[str, dict]] = []
    for rec in toolkit.records:
        if rec.tool_name == "rank_anomalies" and rec.args.get("modality") == "metrics" and rec.ok:
            for item in rec.result.get("ranked", [])[:2]:
                if item.get("name"):
                    extra_calls.append(("get_metric", {"name": item["name"], "points": 20}))
            break
    if provider.provider_name == "ollama":
        for rec in toolkit.records:
            if rec.ok and rec.tool_name == "rank_anomalies" and rec.args.get("modality") == "trace_latency":
                ranked = rec.result.get("ranked", [])
                name = ranked[0].get("name", "") if ranked else ""
                service = next((c for c in sorted(candidate_services, key=len, reverse=True)
                                if name.startswith(c + "_")), None)
                if service and len(toolkit.records) + len(extra_calls) < min(16, settings.max_tool_calls_per_run):
                    extra_calls.append(("trace_summary", {"service": service, "top_k": 3}))
                break
    for tool_name, args in extra_calls:
        ev = await asyncio.to_thread(toolkit.call_tool, tool_name, args)
        events.append(
            RunEvent(
                seq=len(events) + 1,
                run_id=run_id,
                thread_id=thread_id,
                monotonic_ms=round((time.perf_counter() - t0) * 1000, 2),
                node="baseline",
                event_type="tool_called",
                status="running",
                message=f"baseline: {tool_name} -> {ev.evidence_id}",
                details={"evidence_id": ev.evidence_id, "tool": tool_name, "ok": ev.ok},
            )
        )

    try:
        llm_out, llm_usage = await asyncio.wait_for(
            provider.generate_baseline(summary, toolkit.records),
            timeout=90 if provider.provider_name == "ollama" else settings.judge_timeout_s,
        )
        valid_ranked = []
        for c in llm_out.ranked_services:
            norm = c.strip().lower()
            if is_valid_candidate(norm, candidate_services, candidate_indicators):
                if norm not in valid_ranked:
                    valid_ranked.append(norm)
        ev_map = {e.evidence_id for e in toolkit.records}
        verified_eids = [eid for eid in llm_out.cited_evidence_ids if eid in ev_map]
        unsupported_local = provider.provider_name == "ollama" and (
            not verified_eids or len(verified_eids) != len(llm_out.cited_evidence_ids)
            or not llm_out.rationale.strip()
        )
        local = provider.provider_name == "ollama"
        cited_services = {service for rec in toolkit.records
                          if rec.ok and rec.evidence_id in verified_eids and rec.tool_name != "describe_case"
                          for service in rec.referenced_services}
        if unsupported_local:
            llm_out.uncertainties.append("Local model omitted valid evidence citations or an explanation.")
        is_abstained = llm_out.decision == "abstain" or not valid_ranked or unsupported_local
        provisional = [s for s in valid_ranked if s in cited_services] if local and is_abstained and not unsupported_local else []
        abstention_reason = llm_out.abstention_reason
        if local and is_abstained and not abstention_reason:
            abstention_reason = ("Citation or explanation validation failed." if unsupported_local else
                                 "No candidate service passed vocabulary validation." if not valid_ranked else
                                 "The model chose abstention without specifying the unresolved causal question.")
        verdict = JudgeVerdict(
            decision="abstain" if is_abstained else "accept",
            round_num=1,
            attempt=1,
            ranked_services=[] if is_abstained else valid_ranked,
            provisional_services=provisional,
            abstention_reason=abstention_reason if is_abstained else "",
            next_check=llm_out.next_check,
            cited_evidence_ids=llm_out.cited_evidence_ids,
            verified_evidence_ids=verified_eids,
            uncertainties=llm_out.uncertainties,
            rationale=llm_out.rationale,
            confidence=0.0 if is_abstained else llm_out.confidence,
            is_abstained=is_abstained,
            usage=llm_usage,
        )
        status = "abstained" if is_abstained else "succeeded"
        total_usage = UsageStats(
            tool_calls=len(toolkit.records),
            is_fixture=provider.is_fixture,
            model_id=provider.model_id,
        ).add(llm_usage)
        events.append(
            RunEvent(
                seq=len(events) + 1,
                run_id=run_id,
                thread_id=thread_id,
                monotonic_ms=round((time.perf_counter() - t0) * 1000, 2),
                node="baseline",
                event_type="run_abstained" if is_abstained else "run_completed",
                status=status,  # type: ignore[arg-type]
                message=f"Single-agent baseline finished ({status})",
                details={"ranked_services": verdict.ranked_services},
            )
        )
        return RunSummary(
            run_id=run_id,
            thread_id=thread_id,
            case_id=summary.case_id,
            system=summary.system,
            architecture="single_agent",
            provider=provider.provider_name,
            model_id=provider.model_id,
            is_fixture=provider.is_fixture,
            status=status,  # type: ignore[arg-type]
            failure_injection=FailureInjectionConfig(mode="none"),
            started_at=started_at,
            finished_at=utc_now_iso(),
            wall_time_ms=round((time.perf_counter() - t0) * 1000),
            executed_nodes=["baseline"],
            node_statuses={"baseline": status},  # type: ignore[dict-item]
            verdict=verdict,
            evidence=toolkit.records,
            events=events,
            usage=total_usage,
        )
    except Exception as exc:
        events.append(
            RunEvent(
                seq=len(events) + 1,
                run_id=run_id,
                thread_id=thread_id,
                monotonic_ms=round((time.perf_counter() - t0) * 1000, 2),
                node="baseline",
                event_type="run_failed",
                status="failed",
                message=f"Single-agent baseline failed: {exc}",
            )
        )
        return RunSummary(
            run_id=run_id,
            thread_id=thread_id,
            case_id=summary.case_id,
            system=summary.system,
            architecture="single_agent",
            provider=provider.provider_name,
            model_id=provider.model_id,
            is_fixture=provider.is_fixture,
            status="failed",
            failure_injection=FailureInjectionConfig(mode="none"),
            started_at=started_at,
            finished_at=utc_now_iso(),
            wall_time_ms=round((time.perf_counter() - t0) * 1000),
            executed_nodes=["baseline"],
            node_statuses={"baseline": "failed"},
            verdict=JudgeVerdict(
                decision="failed",
                is_abstained=True,
                error_details=f"{type(exc).__name__}: {exc}",
                rationale="Single-agent baseline failed.",
            ),
            evidence=toolkit.records,
            events=events,
            usage=UsageStats(
                tool_calls=len(toolkit.records),
                is_fixture=provider.is_fixture,
                model_id=provider.model_id,
            ),
            error_details=f"{type(exc).__name__}: {exc}",
        )
