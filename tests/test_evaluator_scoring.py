"""Verify independent evaluation scoring, denominators, and artifact export."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from faultline.eval.runner import run_benchmark_suite
from faultline.eval.scorer import score_configuration
from faultline.schemas import FailureInjectionConfig, JudgeVerdict, RunSummary, UsageStats, utc_now_iso


def _fake_run(
    case_id: str,
    *,
    status: str,
    ranks: list[str],
    is_abstained: bool = False,
    is_degraded: bool = False,
    failure_mode: str = "none",
    confidence: float = 0.8,
) -> RunSummary:
    return RunSummary(
        run_id=f"r-{case_id}",
        thread_id=f"t-{case_id}",
        case_id=case_id,
        system="Online Boutique",
        architecture="multi_agent",
        provider="fixture",
        model_id="offline-deterministic-fixture",
        is_fixture=True,
        status=status,  # type: ignore[arg-type]
        failure_injection=FailureInjectionConfig(
            target_node="metrics" if failure_mode != "none" else None,
            mode=failure_mode,  # type: ignore[arg-type]
        ),
        started_at=utc_now_iso(),
        finished_at=utc_now_iso(),
        wall_time_ms=100,
        verdict=JudgeVerdict(
            decision="abstain" if is_abstained else ("degraded" if is_degraded else "accept"),
            ranked_services=ranks,
            is_abstained=is_abstained,
            is_degraded=is_degraded,
            confidence=confidence,
        ),
        usage=UsageStats(is_fixture=True, model_id="offline-deterministic-fixture"),
    )


def test_scorer_counts_abstentions_and_failures_as_misses_with_exact_denominator() -> None:
    answers_by_case = {
        "c1": {"case_id": "c1", "service": "checkoutservice", "fault": "cpu", "n_candidate_services": 5, "answer_in_candidates": True},
        "c2": {"case_id": "c2", "service": "cartservice", "fault": "mem", "n_candidate_services": 5, "answer_in_candidates": True},
        "c3": {"case_id": "c3", "service": "adservice", "fault": "delay", "n_candidate_services": 5, "answer_in_candidates": True},
        "c4": {"case_id": "c4", "service": "paymentservice", "fault": "loss", "n_candidate_services": 5, "answer_in_candidates": True},
        # Unrun extra case outside cohort must not enter denominator
        "c_unrun": {"case_id": "c_unrun", "service": "emailservice", "fault": "disk", "n_candidate_services": 5, "answer_in_candidates": True},
    }
    scored_ids = ["c1", "c2", "c3", "c4"]
    runs = [
        _fake_run("c1", status="succeeded", ranks=["checkoutservice", "frontend"]),
        _fake_run("c2", status="abstained", ranks=["cartservice"], is_abstained=True),
        _fake_run("c3", status="failed", ranks=[], is_abstained=True, failure_mode="permanent_failure"),
        _fake_run("c4", status="degraded", ranks=["frontend", "paymentservice"], is_degraded=True, failure_mode="timeout", confidence=0.85),
    ]

    summary, rows = score_configuration(
        config_name="test_cfg",
        runs=runs,
        answers_by_case=answers_by_case,
        scored_case_ids=scored_ids,
    )

    assert summary["n_cases"] == 4
    assert summary["n_answered"] == 2  # c1 and c4
    assert summary["ac_at_1"] == 0.25  # 1/4 overall
    assert summary["ac_at_3"] == 0.50  # (c1 + c4) / 4
    assert summary["ac_at_1_answered"] == 0.50  # 1/2 answered
    assert summary["abstention_rate"] == 0.25  # c2
    assert summary["failure_rate"] == 0.25  # c3
    assert len(rows) == 4


async def test_benchmark_runner_exports_all_artifacts(tmp_path: Path, synthetic_blind_env) -> None:
    out_dir = tmp_path / "eval_out"
    bundle = await run_benchmark_suite(
        settings=synthetic_blind_env["settings"],
        out_dir=out_dir,
        provider_name="fixture",
    )

    assert bundle["manifest"]["is_fixture"] is True
    assert bundle["manifest"]["benchmark_mode"] == "fixture_dry_run"
    assert (out_dir / "metrics.csv").is_file()
    assert (out_dir / "per_case.csv").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "multi_agent_healthy" / "predictions.jsonl").is_file()
    assert (out_dir / "traces" / "demo_checkpoint_resume.json").is_file()

    with (out_dir / "metrics.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {r["config"] for r in rows} == {
        "single_agent_baseline",
        "multi_agent_healthy",
        "multi_agent_failure_no_recovery",
        "multi_agent_failure_recovery",
    }
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["demos"]["checkpoint_resume"]["resumed_status"] == "succeeded"
