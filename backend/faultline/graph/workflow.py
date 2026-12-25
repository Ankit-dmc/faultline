"""Native LangGraph StateGraph orchestrator with true fan-out/fan-in and fault tolerance."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import NodeError, NodeTimeoutError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, Send, TimeoutPolicy

from faultline.agents.validator import aggregate_evidence
from faultline.agents.workers import run_judge_role, run_planner_role, run_worker_role
from faultline.config import Settings
from faultline.graph.fault_injection import (
    PermanentWorkerError,
    RunInterruptedError,
    TransientWorkerError,
    canonical_node_target,
    get_runtime,
)
from faultline.graph.state import FaultLineState, WorkerTaskInput
from faultline.schemas import (
    BlindCaseSummary,
    EvidenceRecord,
    FailureInjectionConfig,
    JudgeVerdict,
    PlannerRecord,
    ValidationReport,
    WorkerDirective,
    WorkerReport,
    WorkerRole,
    utc_now_iso,
)


def _is_retryable(exc: Exception) -> bool:
    """Retry transient errors, permanent test injections, timeouts, and parser hiccups—never interruptions."""
    if isinstance(exc, RunInterruptedError):
        return False
    return isinstance(
        exc,
        (
            TransientWorkerError,
            PermanentWorkerError,
            NodeTimeoutError,
            TimeoutError,
            ConnectionError,
            ValueError,
        ),
    )


def build_faultline_graph(
    *,
    settings: Settings,
    failure_config: FailureInjectionConfig,
    checkpointer: BaseCheckpointSaver | None = None,
    interrupt_before: list[str] | None = None,
    execution_pass: int = 1,
):
    """Compile the native LangGraph StateGraph with explicit bounded policies."""

    async def planner_node(state: FaultLineState) -> dict[str, Any]:
        summary = BlindCaseSummary(**state["case_summary"])
        rec, exec_entry = await run_planner_role(
            run_id=state["run_id"],
            summary=summary,
            execution_pass=execution_pass,
        )
        return {
            "planner_record": rec.model_dump(),
            "node_statuses": {"planner": rec.status},
            "execution_log": [exec_entry],
            "usage": rec.usage.model_dump(),
        }

    async def planner_error_handler(state: FaultLineState, error: NodeError) -> Command:
        rt = get_runtime(state["run_id"])
        attempt = await rt.current_attempt("planner", 1)
        err_msg = f"{type(error.error).__name__}: {error.error}"
        rec = PlannerRecord(
            status="failed",
            attempt=attempt,
            started_at=utc_now_iso(),
            finished_at=utc_now_iso(),
            duration_ms=0,
            error_details=err_msg,
        )
        verdict = JudgeVerdict(
            decision="failed",
            round_num=1,
            attempt=1,
            unavailable_evidence=[f"planner: {err_msg}"],
            uncertainties=["Planner failed after bounded retries; no workers dispatched."],
            rationale="Planner failure exhausted bounded retries; halting with honest failed status.",
            is_abstained=True,
            error_details=err_msg,
        )
        await rt.emit(
            node="planner",
            event_type="node_failed",
            attempt=attempt,
            round_num=1,
            status="failed",
            message=f"Planner exhausted retries: {err_msg}",
        )
        return Command(
            update={
                "planner_record": rec.model_dump(),
                "verdict": verdict.model_dump(),
                "node_statuses": {"planner": "failed"},
                "terminal_error": err_msg,
                "execution_log": [
                    {
                        "node": "planner",
                        "round_num": 1,
                        "attempt": attempt,
                        "execution_pass": execution_pass,
                        "status": "failed",
                        "timestamp": utc_now_iso(),
                    }
                ],
            },
            goto=END,
        )

    def route_after_planner(state: FaultLineState) -> list[Send] | str:
        prec = state.get("planner_record")
        if not prec or prec.get("status") != "succeeded" or not prec.get("plan"):
            return END
        plan = prec["plan"]
        sends: list[Send] = []
        for role, key in (
            ("metrics", "metrics_plan"),
            ("logs", "logs_plan"),
            ("traces", "traces_plan"),
        ):
            directive = plan[key]
            if directive.get("enabled", True):
                sends.append(
                    Send(
                        f"{role}_worker",
                        {
                            "run_id": state["run_id"],
                            "thread_id": state["thread_id"],
                            "case_id": state["case_id"],
                            "case_summary": state["case_summary"],
                            "directive": directive,
                            "round_num": state["round_num"],
                            "reinvestigate_focus": "",
                        },
                    )
                )
        return sends or END

    def _make_worker_node(role: WorkerRole):
        async def _worker(task: WorkerTaskInput) -> dict[str, Any]:
            summary = BlindCaseSummary(**task["case_summary"])
            directive = WorkerDirective(**task["directive"])
            report, records, usage, exec_entry = await run_worker_role(
                role=role,
                run_id=task["run_id"],
                summary=summary,
                directive=directive,
                round_num=task["round_num"],
                execution_pass=execution_pass,
                reinvestigate_focus=task.get("reinvestigate_focus", ""),
            )
            return {
                "worker_reports": [report.model_dump()],
                "evidence_records": [r.model_dump() for r in records],
                "node_statuses": {role: report.status},
                "execution_log": [exec_entry],
                "usage": usage.model_dump(),
            }

        _worker.__name__ = f"{role}_worker"
        return _worker

    async def worker_error_handler(task: WorkerTaskInput, error: NodeError) -> Command:
        role_str = canonical_node_target(error.node)
        role: WorkerRole = role_str  # type: ignore[assignment]
        rt = get_runtime(task["run_id"])
        round_num = task["round_num"]
        attempt = await rt.current_attempt(error.node, round_num)
        err_msg = f"{type(error.error).__name__}: {error.error}"

        report = WorkerReport(
            role=role,
            round_num=round_num,
            status="failed",
            attempt=attempt,
            started_at=utc_now_iso(),
            finished_at=utc_now_iso(),
            duration_ms=0,
            error_details=err_msg,
            validation_passed=False,
            uncertainties=[f"{role} worker failed after {attempt} attempt(s): {err_msg}"],
        )
        await rt.note_executed(error.node)
        await rt.emit(
            node=error.node,
            event_type="node_failed",
            attempt=attempt,
            round_num=round_num,
            status="failed",
            message=f"{role.capitalize()} worker exhausted retries ({err_msg}); continuing to aggregation",
        )
        return Command(
            update={
                "worker_reports": [report.model_dump()],
                "node_statuses": {role: "failed"},
                "execution_log": [
                    {
                        "node": error.node,
                        "round_num": round_num,
                        "attempt": attempt,
                        "execution_pass": execution_pass,
                        "status": "failed",
                        "timestamp": utc_now_iso(),
                    }
                ],
            },
            goto="aggregate",
        )

    async def aggregate_node(state: FaultLineState) -> dict[str, Any]:
        rt = get_runtime(state["run_id"])
        round_num = state["round_num"]
        await rt.emit(
            node="aggregate",
            event_type="node_started",
            round_num=round_num,
            status="running",
            message=f"Aggregating and validating round {round_num} worker outputs",
        )
        summary = BlindCaseSummary(**state["case_summary"])
        reports = [WorkerReport(**r) for r in state.get("worker_reports", [])]
        evidences = [EvidenceRecord(**e) for e in state.get("evidence_records", [])]

        updated_reports, val_report = aggregate_evidence(
            round_num=round_num,
            summary=summary,
            worker_reports=reports,
            evidence_records=evidences,
            candidate_indicators=state.get("candidate_indicators", []),
        )

        # Update status of rejected workers cleanly in node_statuses and emit validation events
        status_updates: dict[str, str] = {"aggregate": "succeeded"}
        for rep in updated_reports:
            if rep.status == "rejected":
                status_updates[rep.role] = "rejected"
                await rt.emit(
                    node=f"{rep.role}_worker",
                    event_type="validation_failed",
                    attempt=rep.attempt,
                    round_num=rep.round_num,
                    status="rejected",
                    message=f"{rep.role.capitalize()} output rejected: {'; '.join(rep.validation_errors)}",
                    details={"validation_errors": rep.validation_errors},
                )

        await rt.note_executed("aggregate")
        await rt.emit(
            node="aggregate",
            event_type="node_succeeded",
            round_num=round_num,
            status="succeeded",
            message=(
                f"Validation complete: {len(val_report.valid_workers)} valid, "
                f"{len(val_report.rejected_workers)} rejected, "
                f"{len(val_report.failed_workers)} failed"
            ),
            details={
                "valid_workers": val_report.valid_workers,
                "rejected_workers": val_report.rejected_workers,
                "failed_workers": val_report.failed_workers,
            },
        )
        return {
            "validation_report": val_report.model_dump(),
            "node_statuses": status_updates,
            # Append rejected status markers if a report flipped to rejected in this round
            "worker_reports": [
                r.model_dump()
                for r in updated_reports
                if r.status == "rejected" and r.round_num == round_num
            ],
            "execution_log": [
                {
                    "node": "aggregate",
                    "round_num": round_num,
                    "attempt": 1,
                    "execution_pass": execution_pass,
                    "status": "succeeded",
                    "timestamp": utc_now_iso(),
                }
            ],
        }

    async def judge_node(state: FaultLineState) -> dict[str, Any]:
        summary = BlindCaseSummary(**state["case_summary"])
        reports = [WorkerReport(**r) for r in state.get("worker_reports", [])]
        val_report = ValidationReport(**state["validation_report"])
        evidences = [EvidenceRecord(**e) for e in state.get("evidence_records", [])]
        round_num = state["round_num"]
        remaining = max(0, state["max_reinvestigations"] - (round_num - 1))

        verdict, usage, exec_entry = await run_judge_role(
            run_id=state["run_id"],
            summary=summary,
            candidate_indicators=state.get("candidate_indicators", []),
            worker_reports=reports,
            validation=val_report,
            evidence_records=evidences,
            round_num=round_num,
            remaining_reinvestigations=remaining,
            execution_pass=execution_pass,
        )

        next_round = round_num + 1 if verdict.decision == "reinvestigate" else round_num
        judge_status = (
            "abstained"
            if verdict.is_abstained
            else ("degraded" if verdict.is_degraded else "succeeded")
        )
        return {
            "verdict": verdict.model_dump(),
            "round_num": next_round,
            "reinvestigate_targets": list(verdict.reinvestigate_targets),
            "reinvestigate_focus": verdict.reinvestigate_focus,
            "node_statuses": {"judge": judge_status},
            "execution_log": [exec_entry],
            "usage": usage.model_dump(),
        }

    async def judge_error_handler(state: FaultLineState, error: NodeError) -> Command:
        rt = get_runtime(state["run_id"])
        round_num = state["round_num"]
        attempt = await rt.current_attempt("judge", round_num)
        err_msg = f"{type(error.error).__name__}: {error.error}"
        verdict = JudgeVerdict(
            decision="abstain",
            round_num=round_num,
            attempt=attempt,
            unavailable_evidence=[f"judge: {err_msg}"],
            uncertainties=["Judge failed after bounded retries; abstaining honestly."],
            rationale="Judge exhausted retry budget; refusing to fabricate a verdict.",
            is_abstained=True,
            error_details=err_msg,
        )
        await rt.note_executed("judge")
        await rt.emit(
            node="judge",
            event_type="node_failed",
            attempt=attempt,
            round_num=round_num,
            status="abstained",
            message=f"Judge exhausted retries ({err_msg}); abstained",
        )
        return Command(
            update={
                "verdict": verdict.model_dump(),
                "node_statuses": {"judge": "failed"},
                "terminal_error": err_msg,
                "execution_log": [
                    {
                        "node": "judge",
                        "round_num": round_num,
                        "attempt": attempt,
                        "execution_pass": execution_pass,
                        "status": "failed",
                        "timestamp": utc_now_iso(),
                    }
                ],
            },
            goto=END,
        )

    def route_after_judge(state: FaultLineState) -> list[Send] | str:
        verdict = state.get("verdict") or {}
        if verdict.get("decision") != "reinvestigate":
            return END
        targets = verdict.get("reinvestigate_targets") or []
        plan = (state.get("planner_record") or {}).get("plan") or {}
        sends: list[Send] = []
        for role in targets:
            if role in ("metrics", "logs", "traces"):
                directive = plan.get(f"{role}_plan") or {
                    "modality": role,
                    "enabled": True,
                    "focus_questions": [verdict.get("reinvestigate_focus") or "Verify anomaly"],
                    "priority_services": [],
                    "suggested_tools": ["rank_anomalies"],
                }
                sends.append(
                    Send(
                        f"{role}_worker",
                        {
                            "run_id": state["run_id"],
                            "thread_id": state["thread_id"],
                            "case_id": state["case_id"],
                            "case_summary": state["case_summary"],
                            "directive": directive,
                            "round_num": state["round_num"],
                            "reinvestigate_focus": verdict.get("reinvestigate_focus", ""),
                        },
                    )
                )
        return sends or END

    builder = StateGraph(FaultLineState)

    rec_on = failure_config.recovery_enabled
    retry_policy = (
        RetryPolicy(
            max_attempts=failure_config.max_attempts,
            initial_interval=settings.retry_initial_s,
            backoff_factor=settings.retry_backoff,
            max_interval=2.0,
            jitter=False,
            retry_on=_is_retryable,
        )
        if rec_on
        else None
    )

    worker_timeout_s = failure_config.worker_timeout_s or settings.worker_timeout_s
    worker_timeout = TimeoutPolicy(run_timeout=worker_timeout_s)
    planner_timeout = TimeoutPolicy(run_timeout=settings.planner_timeout_s)
    judge_timeout = TimeoutPolicy(run_timeout=settings.judge_timeout_s)

    def _use_err_handler(target: str) -> bool:
        if not rec_on:
            return False
        # Do not swallow simulated interruption on the target node so SQLite checkpoint pauses mid-superstep
        if failure_config.mode == "interruption" and failure_config.target_node == target:
            return False
        return True

    builder.add_node(
        "planner",
        planner_node,
        retry_policy=retry_policy,
        timeout=planner_timeout,
        error_handler=planner_error_handler if _use_err_handler("planner") else None,
    )
    for role in ("metrics", "logs", "traces"):
        builder.add_node(
            f"{role}_worker",
            _make_worker_node(role),  # type: ignore[arg-type]
            input_schema=WorkerTaskInput,
            retry_policy=retry_policy,
            timeout=worker_timeout,
            error_handler=worker_error_handler if _use_err_handler(role) else None,
        )
    builder.add_node("aggregate", aggregate_node)
    builder.add_node(
        "judge",
        judge_node,
        retry_policy=retry_policy,
        timeout=judge_timeout,
        error_handler=judge_error_handler if _use_err_handler("judge") else None,
    )

    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", route_after_planner)
    builder.add_edge("metrics_worker", "aggregate")
    builder.add_edge("logs_worker", "aggregate")
    builder.add_edge("traces_worker", "aggregate")
    builder.add_edge("aggregate", "judge")
    builder.add_conditional_edges("judge", route_after_judge)

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_before or None,
    )
