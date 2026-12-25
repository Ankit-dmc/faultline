"""Verify SQLite checkpoint persistence and resume reusing committed healthy workers."""

from __future__ import annotations

from faultline.graph.runner import execute_run, resume_run
from faultline.schemas import FailureInjectionConfig
from faultline.storage import RunStore


async def test_interruption_and_checkpoint_resume_reuses_committed_work(synthetic_blind_env) -> None:
    settings = synthetic_blind_env["settings"]
    store = RunStore(settings.db_path)
    await store.init()

    interrupted = await execute_run(
        case_id=synthetic_blind_env["case_id"],
        settings=settings,
        store=store,
        failure_config=FailureInjectionConfig(
            target_node="logs",
            mode="interruption",
            recovery_enabled=True,
            clear_on_resume=True,
        ),
    )

    assert interrupted.status == "interrupted"
    assert interrupted.checkpoint_available is True
    assert "planner" in interrupted.executed_nodes
    assert "metrics_worker" in interrupted.executed_nodes
    assert "traces_worker" in interrupted.executed_nodes
    assert "logs_worker" not in interrupted.executed_nodes

    resumed = await resume_run(
        run_id=interrupted.run_id,
        settings=settings,
        store=store,
        clear_interruption=True,
    )

    assert resumed.status == "succeeded"
    assert resumed.thread_id == interrupted.thread_id
    # Committed healthy branches from Pass 1 were NOT re-executed
    assert "planner" in resumed.reused_nodes
    assert "metrics_worker" in resumed.reused_nodes
    assert "traces_worker" in resumed.reused_nodes
    assert "metrics_worker" not in resumed.executed_nodes
    assert "traces_worker" not in resumed.executed_nodes
    # Only interrupted + downstream nodes executed on resume
    assert "logs_worker" in resumed.executed_nodes
    assert "aggregate" in resumed.executed_nodes
    assert "judge" in resumed.executed_nodes


async def test_interrupt_before_judge_resume(synthetic_blind_env) -> None:
    settings = synthetic_blind_env["settings"]
    store = RunStore(settings.db_path)
    await store.init()

    paused = await execute_run(
        case_id=synthetic_blind_env["case_id"],
        settings=settings,
        store=store,
        interrupt_before=["judge"],
    )
    assert paused.status == "interrupted"
    assert "aggregate" in paused.executed_nodes
    assert "judge" not in paused.executed_nodes

    resumed = await resume_run(run_id=paused.run_id, settings=settings, store=store)
    assert resumed.status == "succeeded"
    assert resumed.executed_nodes == ["judge"]
    assert set(["planner", "metrics_worker", "logs_worker", "traces_worker", "aggregate"]).issubset(
        set(resumed.reused_nodes)
    )
