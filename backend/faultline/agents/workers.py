"""Execution logic for FaultLine's five LLM roles: Planner, Metrics, Logs, Traces, Judge."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from faultline.agents.validator import (
    audit_judge_verdict,
    validate_planner_output,
)
from faultline.graph.fault_injection import (
    RunInterruptedError,
    get_runtime,
    maybe_inject_invalid_output,
    maybe_inject_pre_execution_fault,
)
from faultline.schemas import (
    BlindCaseSummary,
    EvidenceRecord,
    JudgeVerdict,
    PlannerRecord,
    UsageStats,
    ValidationReport,
    WorkerDirective,
    WorkerReport,
    WorkerRole,
    utc_now_iso,
)
from faultline.telemetry.blind_toolkit import BlindCaseToolkit


async def run_planner_role(
    run_id: str,
    summary: BlindCaseSummary,
    execution_pass: int,
) -> tuple[PlannerRecord, dict[str, Any]]:
    """Run Planner node with fault injection hooks, validation, and event emission."""
    rt = get_runtime(run_id)
    round_num = 1
    attempt = await rt.next_attempt("planner", round_num)
    started_iso = utc_now_iso()
    t0 = time.perf_counter()

    await rt.emit(
        node="planner",
        event_type="node_started",
        attempt=attempt,
        round_num=round_num,
        status="running",
        message=f"Planner started (attempt {attempt})",
    )

    try:
        await maybe_inject_pre_execution_fault(rt, "planner", round_num, attempt)
        await rt.record_llm_call(1)
        plan, usage = await rt.provider.generate_planner(summary)
        val_errors = validate_planner_output(plan, summary)
        if val_errors:
            raise ValueError(f"Planner output validation failed: {'; '.join(val_errors)}")

        duration_ms = round((time.perf_counter() - t0) * 1000)
        rec = PlannerRecord(
            status="succeeded",
            attempt=attempt,
            started_at=started_iso,
            finished_at=utc_now_iso(),
            duration_ms=duration_ms,
            plan=plan,
            usage=usage,
        )
        await rt.note_executed("planner")
        await rt.emit(
            node="planner",
            event_type="node_succeeded",
            attempt=attempt,
            round_num=round_num,
            status="succeeded",
            message=f"Planner dispatched parallel workers in {duration_ms}ms",
            details={"duration_ms": duration_ms},
        )
        exec_entry = {
            "node": "planner",
            "round_num": round_num,
            "attempt": attempt,
            "execution_pass": execution_pass,
            "status": "succeeded",
            "timestamp": utc_now_iso(),
        }
        return rec, exec_entry

    except asyncio.CancelledError:
        will_retry = rt.failure_config.recovery_enabled and attempt < rt.failure_config.max_attempts
        await rt.emit(
            node="planner",
            event_type="node_timed_out",
            attempt=attempt,
            round_num=round_num,
            status="retrying" if will_retry else "failed",
            message=f"Planner timed out on attempt {attempt}",
        )
        raise
    except RunInterruptedError as exc:
        await rt.emit(
            node="planner",
            event_type="node_interrupted",
            attempt=attempt,
            round_num=round_num,
            status="interrupted",
            message=str(exc),
        )
        raise
    except Exception as exc:
        will_retry = rt.failure_config.recovery_enabled and attempt < rt.failure_config.max_attempts
        await rt.emit(
            node="planner",
            event_type="node_retrying" if will_retry else "node_failed",
            attempt=attempt,
            round_num=round_num,
            status="retrying" if will_retry else "failed",
            message=f"Planner error on attempt {attempt}: {exc}",
        )
        raise


def _initial_tool_plan(role: WorkerRole, summary: BlindCaseSummary) -> list[tuple[str, dict[str, Any]]]:
    """Deterministic initial blind-tool calls per specialist modality."""
    avail = set(summary.available_modalities)
    calls: list[tuple[str, dict[str, Any]]] = [("describe_case", {})]
    if role == "metrics":
        if "metrics" in avail:
            calls.append(("rank_anomalies", {"modality": "metrics", "top_k": 20}))
            calls.append(("list_metrics", {}))
    elif role == "logs":
        if "logts" in avail:
            calls.append(("rank_anomalies", {"modality": "logs", "top_k": 20}))
        if "logs" in avail:
            calls.append(
                (
                    "search_logs",
                    {"pattern": "error|exception|fail|timeout|refused|reset", "limit": 20},
                )
            )
    elif role == "traces":
        if "traces" in avail:
            calls.append(("call_graph", {}))
            calls.append(("trace_summary", {"top_k": 20}))
        if "tracets_lat" in avail:
            calls.append(("rank_anomalies", {"modality": "trace_latency", "top_k": 20}))
        if "tracets_err" in avail:
            calls.append(("rank_anomalies", {"modality": "trace_errors", "top_k": 20}))
    return calls


async def run_worker_role(
    role: WorkerRole,
    run_id: str,
    summary: BlindCaseSummary,
    directive: WorkerDirective,
    round_num: int,
    execution_pass: int,
    reinvestigate_focus: str = "",
) -> tuple[WorkerReport, list[EvidenceRecord], UsageStats, dict[str, Any]]:
    """Run one specialist worker concurrently using an isolated BlindCaseToolkit."""
    rt = get_runtime(run_id)
    node_name = f"{role}_worker"
    attempt = await rt.next_attempt(node_name, round_num)
    started_iso = utc_now_iso()
    t0 = time.perf_counter()

    await rt.emit(
        node=node_name,
        event_type="node_started",
        attempt=attempt,
        round_num=round_num,
        status="running",
        message=f"{role.capitalize()} worker started (round {round_num}, attempt {attempt})",
    )

    try:
        await maybe_inject_pre_execution_fault(rt, node_name, round_num, attempt)

        # Each worker owns an isolated read-only toolkit instance (no shared mutable tool state)
        toolkit = BlindCaseToolkit(
            case_dir=rt.case_dir,
            worker_role=role,
            round_num=round_num,
            attempt=attempt,
            max_calls=10,
        )

        initial_calls = _initial_tool_plan(role, summary)
        await rt.record_tool_calls(len(initial_calls))
        for tool_name, args in initial_calls:
            ev = await asyncio.to_thread(toolkit.call_tool, tool_name, args)
            await rt.emit(
                node=node_name,
                event_type="tool_called",
                attempt=attempt,
                round_num=round_num,
                status="running",
                message=f"{role}: {tool_name} -> {ev.evidence_id}",
                details={"evidence_id": ev.evidence_id, "tool": tool_name, "ok": ev.ok},
            )

        # Optional bounded targeted follow-up tools (1-2 calls)
        total_usage = UsageStats(
            tool_calls=len(toolkit.records),
            is_fixture=rt.provider.is_fixture,
            model_id=rt.provider.model_id,
        )
        if toolkit.records:
            if not rt.provider.is_fixture:
                await rt.record_llm_call(1)
            followups, fu_usage = await rt.provider.select_followup_tools(
                role, summary, directive, toolkit.records, reinvestigate_focus=reinvestigate_focus
            )
            total_usage = total_usage.add(fu_usage)
            allowed_tools = {
                "metrics": {"get_metric", "list_metrics"},
                "logs": {"search_logs"},
                "traces": {"trace_summary"},
            }[role]
            valid_followups = [
                c
                for c in followups[:2]
                if isinstance(c, dict) and c.get("tool") in allowed_tools
            ]
            if valid_followups:
                await rt.record_tool_calls(len(valid_followups))
                for call in valid_followups:
                    ev = await asyncio.to_thread(
                        toolkit.call_tool, call["tool"], call.get("args") or {}
                    )
                    total_usage.tool_calls += 1
                    await rt.emit(
                        node=node_name,
                        event_type="tool_called",
                        attempt=attempt,
                        round_num=round_num,
                        status="running",
                        message=f"{role}: {call['tool']} -> {ev.evidence_id}",
                        details={"evidence_id": ev.evidence_id, "tool": call["tool"], "ok": ev.ok},
                    )

        await rt.record_llm_call(1)
        llm_out, llm_usage = await rt.provider.generate_worker(
            role,
            summary,
            directive,
            toolkit.records,
            reinvestigate_focus=reinvestigate_focus,
        )
        total_usage = total_usage.add(llm_usage)

        # Inject invalid/fabricated output if configured for Mode D
        llm_out = maybe_inject_invalid_output(rt, node_name, round_num, attempt, llm_out)

        duration_ms = round((time.perf_counter() - t0) * 1000)
        report = WorkerReport(
            role=role,
            round_num=round_num,
            status="succeeded",
            attempt=attempt,
            started_at=started_iso,
            finished_at=utc_now_iso(),
            duration_ms=duration_ms,
            candidate_services=llm_out.candidate_services,
            evidence_ids=llm_out.evidence_ids,
            observations=llm_out.observations,
            uncertainties=llm_out.uncertainties,
            summary=llm_out.summary,
            usage=total_usage,
        )
        await rt.note_executed(node_name)
        await rt.emit(
            node=node_name,
            event_type="node_succeeded",
            attempt=attempt,
            round_num=round_num,
            status="succeeded",
            message=f"{role.capitalize()} worker finished in {duration_ms}ms ({len(toolkit.records)} evidence records)",
            details={
                "duration_ms": duration_ms,
                "top_candidates": llm_out.candidate_services[:3],
            },
        )
        exec_entry = {
            "node": node_name,
            "round_num": round_num,
            "attempt": attempt,
            "execution_pass": execution_pass,
            "status": "succeeded",
            "timestamp": utc_now_iso(),
        }
        return report, toolkit.records, total_usage, exec_entry

    except asyncio.CancelledError:
        will_retry = rt.failure_config.recovery_enabled and attempt < rt.failure_config.max_attempts
        await rt.emit(
            node=node_name,
            event_type="node_timed_out",
            attempt=attempt,
            round_num=round_num,
            status="retrying" if will_retry else "failed",
            message=f"{role.capitalize()} worker timed out on attempt {attempt}",
        )
        raise
    except RunInterruptedError as exc:
        await rt.emit(
            node=node_name,
            event_type="node_interrupted",
            attempt=attempt,
            round_num=round_num,
            status="interrupted",
            message=str(exc),
        )
        raise
    except Exception as exc:
        will_retry = rt.failure_config.recovery_enabled and attempt < rt.failure_config.max_attempts
        await rt.emit(
            node=node_name,
            event_type="node_retrying" if will_retry else "node_failed",
            attempt=attempt,
            round_num=round_num,
            status="retrying" if will_retry else "failed",
            message=f"{role.capitalize()} worker failed on attempt {attempt}: {exc}",
        )
        raise


async def run_judge_role(
    run_id: str,
    summary: BlindCaseSummary,
    candidate_indicators: list[str],
    worker_reports: list[WorkerReport],
    validation: ValidationReport,
    evidence_records: list[EvidenceRecord],
    round_num: int,
    remaining_reinvestigations: int,
    execution_pass: int,
) -> tuple[JudgeVerdict, UsageStats, dict[str, Any]]:
    """Run Judge node with deterministic grounding verification and finite routing."""
    rt = get_runtime(run_id)
    attempt = await rt.next_attempt("judge", round_num)
    t0 = time.perf_counter()

    await rt.emit(
        node="judge",
        event_type="node_started",
        attempt=attempt,
        round_num=round_num,
        status="running",
        message=f"Judge synthesizing round {round_num} evidence (attempt {attempt})",
    )

    try:
        await maybe_inject_pre_execution_fault(rt, "judge", round_num, attempt)
        await rt.record_llm_call(1)
        judge_out, usage = await rt.provider.generate_judge(
            summary,
            worker_reports,
            validation,
            evidence_records,
            remaining_reinvestigations,
        )
        evidence_map = {e.evidence_id: e for e in evidence_records}
        verdict = audit_judge_verdict(
            judge_out=judge_out,
            validation=validation,
            evidence_map=evidence_map,
            candidate_services=set(summary.candidate_services),
            candidate_indicators={c.lower() for c in candidate_indicators},
            remaining_reinvestigations=remaining_reinvestigations,
            round_num=round_num,
            attempt=attempt,
        )
        verdict = verdict.model_copy(update={"usage": usage})
        duration_ms = round((time.perf_counter() - t0) * 1000)

        status_for_event = (
            "abstained"
            if verdict.is_abstained
            else ("degraded" if verdict.is_degraded else "succeeded")
        )
        if verdict.decision == "reinvestigate":
            event_type = "reinvestigation_requested"
        elif verdict.is_abstained:
            event_type = "run_abstained"
        elif verdict.is_degraded:
            event_type = "node_degraded"
        else:
            event_type = "node_succeeded"

        await rt.note_executed("judge")
        await rt.emit(
            node="judge",
            event_type=event_type,
            attempt=attempt,
            round_num=round_num,
            status=status_for_event,  # type: ignore[arg-type]
            message=(
                f"Judge decision={verdict.decision} in {duration_ms}ms "
                f"(top: {', '.join(verdict.ranked_services[:3]) or 'none'})"
            ),
            details={
                "decision": verdict.decision,
                "ranked_services": verdict.ranked_services,
                "reinvestigate_targets": verdict.reinvestigate_targets,
                "duration_ms": duration_ms,
            },
        )
        exec_entry = {
            "node": "judge",
            "round_num": round_num,
            "attempt": attempt,
            "execution_pass": execution_pass,
            "status": status_for_event,
            "timestamp": utc_now_iso(),
        }
        return verdict, usage, exec_entry

    except asyncio.CancelledError:
        will_retry = rt.failure_config.recovery_enabled and attempt < rt.failure_config.max_attempts
        await rt.emit(
            node="judge",
            event_type="node_timed_out",
            attempt=attempt,
            round_num=round_num,
            status="retrying" if will_retry else "failed",
            message=f"Judge timed out on attempt {attempt}",
        )
        raise
    except RunInterruptedError as exc:
        await rt.emit(
            node="judge",
            event_type="node_interrupted",
            attempt=attempt,
            round_num=round_num,
            status="interrupted",
            message=str(exc),
        )
        raise
    except Exception as exc:
        will_retry = rt.failure_config.recovery_enabled and attempt < rt.failure_config.max_attempts
        await rt.emit(
            node="judge",
            event_type="node_retrying" if will_retry else "node_failed",
            attempt=attempt,
            round_num=round_num,
            status="retrying" if will_retry else "failed",
            message=f"Judge error on attempt {attempt}: {exc}",
        )
        raise
