"""Async execution runner with SQLite checkpointing, resume, and live event streaming."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Optional

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from faultline.agents.baseline import run_single_agent_baseline
from faultline.config import Settings
from faultline.graph.fault_injection import (
    RunInterruptedError,
    RunRuntime,
    register_runtime,
    unregister_runtime,
)
from faultline.graph.workflow import build_faultline_graph
from faultline.providers import build_provider
from faultline.providers.base import LLMProvider
from faultline.schemas import (
    EvidenceRecord,
    FailureInjectionConfig,
    JudgeVerdict,
    NodeStatus,
    PlannerRecord,
    RunEvent,
    RunSummary,
    UsageStats,
    ValidationReport,
    WorkerReport,
    utc_now_iso,
)
from faultline.storage import RunStore
from faultline.telemetry.blind_toolkit import BlindCaseToolkit
from faultline.telemetry.dataset import get_case_dir


def _summary_from_state(
    *,
    run_id: str,
    thread_id: str,
    case_id: str,
    system: str,
    provider: LLMProvider,
    failure_config: FailureInjectionConfig,
    started_at: str,
    wall_time_ms: int,
    state_values: dict[str, Any],
    events: list[RunEvent],
    checkpoint_available: bool,
    status_override: Optional[NodeStatus] = None,
    error_details: Optional[str] = None,
    executed_override: Optional[list[str]] = None,
    reused_override: Optional[list[str]] = None,
) -> RunSummary:
    prec_raw = state_values.get("planner_record")
    planner = PlannerRecord(**prec_raw) if prec_raw else None
    reports = [WorkerReport(**r) for r in state_values.get("worker_reports", [])]
    val_raw = state_values.get("validation_report")
    validation = ValidationReport(**val_raw) if val_raw else None
    verdict_raw = state_values.get("verdict")
    verdict = JudgeVerdict(**verdict_raw) if verdict_raw else None
    evidences = [EvidenceRecord(**e) for e in state_values.get("evidence_records", [])]
    usage_raw = state_values.get("usage") or {}
    usage = UsageStats(**usage_raw) if usage_raw else UsageStats(
        is_fixture=provider.is_fixture, model_id=provider.model_id
    )
    exec_log = state_values.get("execution_log", [])

    if executed_override is not None:
        executed_nodes = executed_override
    else:
        executed_nodes = []
        for entry in exec_log:
            n = entry.get("node")
            if n and n not in executed_nodes:
                executed_nodes.append(n)

    reused_nodes = reused_override or []
    node_statuses = dict(state_values.get("node_statuses", {}))

    if status_override is not None:
        final_status: NodeStatus = status_override
    elif verdict is not None:
        if verdict.decision == "failed":
            final_status = "failed"
        elif verdict.is_abstained:
            final_status = "abstained"
        elif verdict.is_degraded:
            final_status = "degraded"
        else:
            final_status = "succeeded"
    elif state_values.get("terminal_error"):
        final_status = "failed"
    else:
        final_status = "failed"

    return RunSummary(
        run_id=run_id,
        thread_id=thread_id,
        case_id=case_id,
        system=system,
        architecture="multi_agent",
        provider=provider.provider_name,
        model_id=provider.model_id,
        is_fixture=provider.is_fixture,
        status=final_status,
        failure_injection=failure_config,
        started_at=started_at,
        finished_at=utc_now_iso(),
        wall_time_ms=wall_time_ms,
        executed_nodes=executed_nodes,
        reused_nodes=reused_nodes,
        node_statuses=node_statuses,  # type: ignore[arg-type]
        planner=planner,
        worker_reports=reports,
        validation=validation,
        verdict=verdict,
        evidence=evidences,
        events=events,
        usage=usage,
        checkpoint_available=checkpoint_available,
        error_details=error_details or state_values.get("terminal_error"),
    )


async def execute_run(
    *,
    case_id: str,
    settings: Settings,
    store: Optional[RunStore] = None,
    provider: Optional[LLMProvider] = None,
    provider_name: Optional[str] = None,
    model_id: Optional[str] = None,
    architecture: str = "multi_agent",
    failure_config: Optional[FailureInjectionConfig] = None,
    run_id: Optional[str] = None,
    thread_id: Optional[str] = None,
    interrupt_before: Optional[list[str]] = None,
    max_reinvestigations: Optional[int] = None,
) -> RunSummary:
    """Execute one complete or interrupted FaultLine investigation and persist to SQLite."""
    if (provider.provider_name if provider else provider_name or settings.provider) == "ollama" and architecture != "single_agent":
        raise ValueError("Local AI supports single_agent only to limit CPU use; use fixture for multi-agent demos")
    tasks_dir = settings.resolve_path(settings.tasks_dir)
    case_dir = get_case_dir(tasks_dir, case_id)
    chosen_provider = provider or build_provider(
        settings, provider_override=provider_name, model_override=model_id
    )
    f_cfg = failure_config or FailureInjectionConfig()
    run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
    thread_id = thread_id or f"thread-{run_id}"

    if architecture == "single_agent":
        summary = await run_single_agent_baseline(
            case_dir=case_dir,
            provider=chosen_provider,
            settings=settings,
            run_id=run_id,
        )
        if store is not None:
            await store.save_run(summary)
            for ev in summary.events:
                await store.append_event(ev)
            await store.close_stream(run_id)
        return summary

    tk = BlindCaseToolkit(case_dir=case_dir, worker_role="planner", max_calls=2)
    case_summary = tk.summary()
    candidate_indicators = list(tk.task.get("candidate_indicators", []))

    started_at = utc_now_iso()
    t0 = time.perf_counter()

    # Persist initial queued/running run record immediately so SSE subscribers find it
    if store is not None:
        await store.save_run(
            RunSummary(
                run_id=run_id,
                thread_id=thread_id,
                case_id=case_id,
                system=case_summary.system,
                architecture="multi_agent",
                provider=chosen_provider.provider_name,
                model_id=chosen_provider.model_id,
                is_fixture=chosen_provider.is_fixture,
                status="running",
                failure_injection=f_cfg,
                started_at=started_at,
                node_statuses={
                    "planner": "queued",
                    "metrics": "queued",
                    "logs": "queued",
                    "traces": "queued",
                    "aggregate": "queued",
                    "judge": "queued",
                },
            )
        )

    async def _on_event(ev: RunEvent) -> None:
        if store is not None:
            await store.append_event(ev)

    rt = RunRuntime(
        run_id=run_id,
        thread_id=thread_id,
        execution_pass=1,
        case_dir=case_dir,
        provider=chosen_provider,
        settings=settings,
        failure_config=f_cfg,
        started_monotonic=time.monotonic(),
        event_callback=_on_event,
    )
    register_runtime(rt)

    ckpt_db = settings.resolve_path(settings.checkpoint_db_path)
    ckpt_db.parent.mkdir(parents=True, exist_ok=True)

    initial_state = {
        "run_id": run_id,
        "thread_id": thread_id,
        "case_id": case_id,
        "case_summary": case_summary.model_dump(),
        "candidate_indicators": candidate_indicators,
        "round_num": 1,
        "max_reinvestigations": (
            settings.max_reinvestigations
            if max_reinvestigations is None
            else max_reinvestigations
        ),
        "reinvestigate_targets": [],
        "reinvestigate_focus": "",
        "planner_record": None,
        "worker_reports": [],
        "evidence_records": [],
        "validation_report": None,
        "verdict": None,
        "node_statuses": {
            "planner": "queued",
            "metrics": "queued",
            "logs": "queued",
            "traces": "queued",
            "aggregate": "queued",
            "judge": "queued",
        },
        "execution_log": [],
        "usage": UsageStats(
            is_fixture=chosen_provider.is_fixture, model_id=chosen_provider.model_id
        ).model_dump(),
        "terminal_error": None,
    }

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": settings.recursion_limit,
    }

    try:
        await rt.emit(
            node="graph",
            event_type="run_started",
            status="running",
            message=f"FaultLine investigation started for {case_id} (provider={chosen_provider.provider_name}, failure={f_cfg.mode})",
            details={"failure_injection": f_cfg.model_dump()},
        )

        async with AsyncSqliteSaver.from_conn_string(str(ckpt_db)) as checkpointer:
            await checkpointer.setup()
            graph = build_faultline_graph(
                settings=settings,
                failure_config=f_cfg,
                checkpointer=checkpointer,
                interrupt_before=interrupt_before,
                execution_pass=1,
            )

            interrupted = False
            crash_error: Optional[str] = None
            try:
                await graph.ainvoke(initial_state, config=config)
            except RunInterruptedError as exc:
                interrupted = True
                crash_error = str(exc)
            except Exception as exc:
                crash_error = f"{type(exc).__name__}: {exc}"

            snap = await graph.aget_state(config)
            state_values = dict(snap.values or initial_state)
            has_pending = bool(snap.next)

            if interrupted or (crash_error is None and has_pending):
                await rt.emit(
                    node="checkpoint",
                    event_type="checkpoint_saved",
                    status="interrupted",
                    message=(
                        f"Checkpoint persisted in SQLite (pending: {', '.join(snap.next) or 'worker task'})"
                    ),
                    details={"next": list(snap.next), "thread_id": thread_id},
                )
                status_override: Optional[NodeStatus] = "interrupted"
            elif crash_error is not None:
                await rt.emit(
                    node="graph",
                    event_type="run_failed",
                    status="failed",
                    message=f"Run failed without recovery: {crash_error}",
                )
                status_override = "failed"
            else:
                verdict = state_values.get("verdict") or {}
                done_type = "run_abstained" if verdict.get("is_abstained") else "run_completed"
                done_status: NodeStatus = (
                    "abstained"
                    if verdict.get("is_abstained")
                    else ("degraded" if verdict.get("is_degraded") else "succeeded")
                )
                await rt.emit(
                    node="graph",
                    event_type=done_type,
                    status=done_status,
                    message=f"Investigation finished ({done_status})",
                    details={"decision": verdict.get("decision")},
                )
                status_override = None

            summary = _summary_from_state(
                run_id=run_id,
                thread_id=thread_id,
                case_id=case_id,
                system=case_summary.system,
                provider=chosen_provider,
                failure_config=f_cfg,
                started_at=started_at,
                wall_time_ms=round((time.perf_counter() - t0) * 1000),
                state_values=state_values,
                events=list(rt.emitted_events),
                checkpoint_available=True,
                status_override=status_override,
                error_details=crash_error,
            )
            if store is not None:
                await store.save_run(summary)
                await store.close_stream(run_id)
            return summary
    finally:
        unregister_runtime(run_id)


async def resume_run(
    *,
    run_id: str,
    settings: Settings,
    store: RunStore,
    provider: Optional[LLMProvider] = None,
    clear_interruption: bool = True,
) -> RunSummary:
    """Resume an interrupted/crashed run from its SQLite checkpoint reusing committed work."""
    prev = await store.get_run(run_id)
    if prev is None:
        raise FileNotFoundError(f"Run {run_id!r} not found")
    if prev.architecture != "multi_agent":
        raise ValueError("Checkpoint resume is supported only for multi_agent runs")

    tasks_dir = settings.resolve_path(settings.tasks_dir)
    case_dir = get_case_dir(tasks_dir, prev.case_id)
    chosen_provider = provider or build_provider(
        settings, provider_override=prev.provider, model_override=prev.model_id
    )

    f_cfg = prev.failure_injection.model_copy()
    if clear_interruption and f_cfg.mode == "interruption":
        f_cfg = FailureInjectionConfig(
            mode="none",
            recovery_enabled=f_cfg.recovery_enabled,
            max_attempts=f_cfg.max_attempts,
            worker_timeout_s=f_cfg.worker_timeout_s,
        )

    existing_events = await store.get_events(run_id)
    next_pass = 2

    await store.save_run(prev.model_copy(update={"status": "running"}))

    async def _on_event(ev: RunEvent) -> None:
        await store.append_event(ev)

    rt = RunRuntime(
        run_id=run_id,
        thread_id=prev.thread_id,
        execution_pass=next_pass,
        case_dir=case_dir,
        provider=chosen_provider,
        settings=settings,
        failure_config=f_cfg,
        started_monotonic=time.monotonic(),
        event_seq=existing_events[-1].seq if existing_events else 0,
        event_callback=_on_event,
    )
    register_runtime(rt)

    ckpt_db = settings.resolve_path(settings.checkpoint_db_path)
    config = {
        "configurable": {"thread_id": prev.thread_id},
        "recursion_limit": settings.recursion_limit,
    }
    t0 = time.perf_counter()

    try:
        await rt.emit(
            node="checkpoint",
            event_type="checkpoint_resumed",
            status="running",
            message=f"Resuming thread {prev.thread_id} from SQLite checkpoint",
        )

        async with AsyncSqliteSaver.from_conn_string(str(ckpt_db)) as checkpointer:
            await checkpointer.setup()
            graph = build_faultline_graph(
                settings=settings,
                failure_config=f_cfg,
                checkpointer=checkpointer,
                interrupt_before=None,
                execution_pass=next_pass,
            )

            pre_snap = await graph.aget_state(config)
            if not pre_snap or not pre_snap.values:
                raise RuntimeError(f"No SQLite checkpoint found for thread_id={prev.thread_id!r}")

            crash_error: Optional[str] = None
            try:
                await graph.ainvoke(None, config=config)
            except Exception as exc:
                crash_error = f"{type(exc).__name__}: {exc}"

            snap = await graph.aget_state(config)
            state_values = dict(snap.values or {})
            exec_log = state_values.get("execution_log", [])

            pass1_succeeded = [
                e["node"]
                for e in exec_log
                if e.get("execution_pass") == 1 and e.get("status") == "succeeded"
            ]
            pass2_ran = [
                e["node"] for e in exec_log if e.get("execution_pass", 1) >= next_pass
            ]
            reused_nodes = [n for n in pass1_succeeded if n not in pass2_ran]

            if crash_error is None:
                verdict = state_values.get("verdict") or {}
                done_type = "run_abstained" if verdict.get("is_abstained") else "run_completed"
                done_status: NodeStatus = (
                    "abstained"
                    if verdict.get("is_abstained")
                    else ("degraded" if verdict.get("is_degraded") else "succeeded")
                )
                await rt.emit(
                    node="graph",
                    event_type=done_type,
                    status=done_status,
                    message=(
                        f"Resumed run completed ({done_status}); reused from checkpoint: "
                        f"{', '.join(reused_nodes) or 'none'}"
                    ),
                    details={"reused_nodes": reused_nodes, "resumed_executed": pass2_ran},
                )
            else:
                await rt.emit(
                    node="graph",
                    event_type="run_failed",
                    status="failed",
                    message=f"Resumed run failed: {crash_error}",
                )

            all_events = existing_events + list(rt.emitted_events)
            summary = _summary_from_state(
                run_id=run_id,
                thread_id=prev.thread_id,
                case_id=prev.case_id,
                system=prev.system,
                provider=chosen_provider,
                failure_config=f_cfg,
                started_at=prev.started_at,
                wall_time_ms=prev.wall_time_ms + round((time.perf_counter() - t0) * 1000),
                state_values=state_values,
                events=all_events,
                checkpoint_available=True,
                status_override="failed" if crash_error else None,
                error_details=crash_error,
                executed_override=pass2_ran,
                reused_override=reused_nodes,
            )
            await store.save_run(summary)
            await store.close_stream(run_id)
            return summary
    finally:
        unregister_runtime(run_id)
