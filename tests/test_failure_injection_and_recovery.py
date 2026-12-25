"""Tests for all runtime failure injection modes, recovery, validation rejection, and abstention."""

from __future__ import annotations

from faultline.graph.runner import execute_run
from faultline.providers.fixture_provider import FixtureProvider
from faultline.schemas import FailureInjectionConfig, JudgeLLMOutput
from faultline.storage import RunStore


async def test_transient_error_recovers_on_second_attempt(synthetic_blind_env) -> None:
    settings = synthetic_blind_env["settings"]
    store = RunStore(settings.db_path)

    summary = await execute_run(
        case_id=synthetic_blind_env["case_id"],
        settings=settings,
        store=store,
        failure_config=FailureInjectionConfig(
            target_node="metrics",
            mode="transient_error",
            recovery_enabled=True,
            max_attempts=3,
            fail_attempts=1,
        ),
    )

    assert summary.status == "succeeded"
    metrics_reps = [r for r in summary.worker_reports if r.role == "metrics"]
    assert metrics_reps and metrics_reps[-1].attempt == 2
    assert any(
        e.node == "metrics_worker" and e.event_type == "node_retrying"
        for e in summary.events
    )


async def test_transient_error_fails_when_recovery_disabled(synthetic_blind_env) -> None:
    settings = synthetic_blind_env["settings"]
    store = RunStore(settings.db_path)

    summary = await execute_run(
        case_id=synthetic_blind_env["case_id"],
        settings=settings,
        store=store,
        failure_config=FailureInjectionConfig(
            target_node="metrics",
            mode="transient_error",
            recovery_enabled=False,
            fail_attempts=1,
        ),
    )

    assert summary.status == "failed"
    assert summary.error_details is not None


async def test_actual_timeout_cancels_late_response_and_degrades(synthetic_blind_env) -> None:
    settings = synthetic_blind_env["settings"]
    store = RunStore(settings.db_path)

    summary = await execute_run(
        case_id=synthetic_blind_env["case_id"],
        settings=settings,
        store=store,
        failure_config=FailureInjectionConfig(
            target_node="logs",
            mode="timeout",
            timeout_delay_s=0.9,
            worker_timeout_s=0.25,
            recovery_enabled=True,
            max_attempts=2,
            fail_attempts=5,
        ),
        max_reinvestigations=0,
    )

    assert summary.status == "degraded"
    assert summary.verdict is not None
    assert summary.verdict.is_degraded is True
    assert any("logs" in u for u in summary.verdict.unavailable_evidence)

    logs_reps = [r for r in summary.worker_reports if r.role == "logs"]
    assert len(logs_reps) == 1
    assert logs_reps[0].status == "failed"
    assert "NodeTimeoutError" in (logs_reps[0].error_details or "")
    # No late evidence records committed from the timed-out worker
    assert not any(e.worker_role == "logs" for e in summary.evidence)
    assert any(
        e.node == "logs_worker" and e.event_type == "node_timed_out"
        for e in summary.events
    )


async def test_permanent_failure_preserves_healthy_branches(synthetic_blind_env) -> None:
    settings = synthetic_blind_env["settings"]
    store = RunStore(settings.db_path)

    summary = await execute_run(
        case_id=synthetic_blind_env["case_id"],
        settings=settings,
        store=store,
        failure_config=FailureInjectionConfig(
            target_node="traces",
            mode="permanent_failure",
            recovery_enabled=True,
            max_attempts=2,
        ),
        max_reinvestigations=0,
    )

    assert summary.status == "degraded"
    assert summary.node_statuses.get("metrics") == "succeeded"
    assert summary.node_statuses.get("logs") == "succeeded"
    assert summary.node_statuses.get("traces") == "failed"
    assert summary.verdict is not None
    assert summary.verdict.decision == "degraded"
    assert len(summary.verdict.ranked_services) >= 1


async def test_invalid_evidence_rejected_and_reinvestigated(synthetic_blind_env) -> None:
    settings = synthetic_blind_env["settings"]
    store = RunStore(settings.db_path)

    summary = await execute_run(
        case_id=synthetic_blind_env["case_id"],
        settings=settings,
        store=store,
        failure_config=FailureInjectionConfig(
            target_node="metrics",
            mode="invalid_output",
            invalid_variant="nonexistent_evidence_id",
            recovery_enabled=True,
            fail_attempts=1,
        ),
        max_reinvestigations=1,
    )

    assert summary.status == "succeeded"
    assert any(e.event_type == "validation_failed" for e in summary.events)
    assert any(e.event_type == "reinvestigation_requested" for e in summary.events)
    assert summary.verdict is not None
    assert summary.verdict.round_num == 2


async def test_altered_numeric_causes_rejection_and_finite_abstention(synthetic_blind_env) -> None:
    settings = synthetic_blind_env["settings"]
    store = RunStore(settings.db_path)

    # All workers fail or output altered numeric -> finite routing -> abstain
    class AllBadJudgeProvider(FixtureProvider):
        async def generate_judge(
            self, summary, worker_reports, validation, evidence_records, remaining_reinvestigations
        ):
            # Force judge to attempt reinvestigation forever; validator/audit must bound it
            return (
                JudgeLLMOutput(
                    decision="reinvestigate",
                    reinvestigate_targets=["metrics"],
                    reinvestigate_focus="loop",
                    rationale="Testing finite loop bound",
                    confidence=0.1,
                ),
                self._usage(),
            )

    summary = await execute_run(
        case_id=synthetic_blind_env["case_id"],
        settings=settings,
        store=store,
        provider=AllBadJudgeProvider(),
        failure_config=FailureInjectionConfig(
            target_node="metrics",
            mode="invalid_output",
            invalid_variant="altered_numeric",
            recovery_enabled=True,
            fail_attempts=2,
        ),
        max_reinvestigations=1,
    )

    assert summary.verdict is not None
    assert summary.verdict.round_num <= 2
    assert any(e.event_type == "validation_failed" for e in summary.events)
    assert summary.validation is not None
    assert any(not c.passed for c in summary.validation.numeric_checks)


async def test_all_workers_permanent_failure_abstains(synthetic_blind_env) -> None:
    settings = synthetic_blind_env["settings"]
    store = RunStore(settings.db_path)

    class FailingProvider(FixtureProvider):
        async def generate_worker(self, role, summary, directive, evidence_records, reinvestigate_focus=""):
            raise RuntimeError(f"all workers unavailable: {role}")

    summary = await execute_run(
        case_id=synthetic_blind_env["case_id"],
        settings=settings,
        store=store,
        provider=FailingProvider(),
        failure_config=FailureInjectionConfig(mode="none", recovery_enabled=True, max_attempts=1),
        max_reinvestigations=0,
    )

    assert summary.status == "abstained"
    assert summary.verdict is not None
    assert summary.verdict.is_abstained is True
    assert summary.verdict.ranked_services == []
