"""Verify genuine parallel worker execution inside LangGraph via synchronization barrier."""

from __future__ import annotations

import asyncio
from datetime import datetime

from faultline.graph.runner import execute_run
from faultline.providers.fixture_provider import FixtureProvider
from faultline.schemas import FailureInjectionConfig
from faultline.storage import RunStore


class BarrierFixtureProvider(FixtureProvider):
    """Test fixture provider enforcing a 3-way asyncio.Barrier across specialist workers."""

    def __init__(self) -> None:
        super().__init__()
        self._barrier = asyncio.Barrier(3)

    async def generate_worker(
        self,
        role,
        summary,
        directive,
        evidence_records,
        reinvestigate_focus="",
    ):
        # If LangGraph ran workers sequentially, this barrier would deadlock/timeout.
        await asyncio.wait_for(self._barrier.wait(), timeout=2.0)
        return await super().generate_worker(
            role, summary, directive, evidence_records, reinvestigate_focus
        )


async def test_parallel_workers_synchronize_and_overlap(synthetic_blind_env) -> None:
    settings = synthetic_blind_env["settings"]
    store = RunStore(settings.db_path)
    provider = BarrierFixtureProvider()

    summary = await execute_run(
        case_id=synthetic_blind_env["case_id"],
        settings=settings,
        store=store,
        provider=provider,
        failure_config=FailureInjectionConfig(mode="none"),
    )

    assert summary.status == "succeeded"
    assert summary.verdict is not None
    assert summary.verdict.decision == "accept"
    assert len(summary.worker_reports) == 3

    # Also verify overlapping execution time windows across workers
    intervals = [
        (
            datetime.fromisoformat(r.started_at).timestamp(),
            datetime.fromisoformat(r.finished_at).timestamp(),
        )
        for r in summary.worker_reports
    ]
    latest_start = max(s for s, _ in intervals)
    earliest_end = min(e for _, e in intervals)
    assert latest_start <= earliest_end
