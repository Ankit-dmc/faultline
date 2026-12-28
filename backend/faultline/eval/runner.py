"""Benchmark runner for FaultLine across the frozen RCAEval RE2-OB cohort."""

from __future__ import annotations

import argparse
import asyncio
import csv
import importlib.metadata
import json
from pathlib import Path
from typing import Any, Optional

from RCAEval.agent.predictions import load_answers

from faultline.config import Settings, get_settings
from faultline.eval.cohort import build_and_freeze_cohort
from faultline.eval.scorer import score_configuration
from faultline.graph.runner import execute_run, resume_run
from faultline.providers import build_provider
from faultline.schemas import FailureInjectionConfig, RunSummary, utc_now_iso
from faultline.storage import RunStore


def _package_versions() -> dict[str, str]:
    pkgs = [
        "RCAEval",
        "langgraph",
        "langgraph-checkpoint",
        "langgraph-checkpoint-sqlite",
        "httpx",
        "pydantic",
        "fastapi",
    ]
    out: dict[str, str] = {}
    for p in pkgs:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = "not-installed"
    return out


def deterministic_failure_schedule(
    case_ids: list[str], *, recovery_enabled: bool
) -> dict[str, FailureInjectionConfig]:
    """Deterministic matched failure schedule across target roles and fault modes."""
    targets = ("metrics", "logs", "traces")
    modes = ("transient_error", "timeout", "permanent_failure")
    schedule: dict[str, FailureInjectionConfig] = {}
    for idx, case_id in enumerate(case_ids):
        target = targets[idx % len(targets)]
        mode = modes[(idx // len(targets)) % len(modes)]
        schedule[case_id] = FailureInjectionConfig(
            target_node=target,  # type: ignore[arg-type]
            mode=mode,  # type: ignore[arg-type]
            timeout_delay_s=6.5,
            worker_timeout_s=5.0,
            recovery_enabled=recovery_enabled,
            max_attempts=2 if mode == "timeout" else 3,
            fail_attempts=1 if mode == "transient_error" else 4,
        )
    return schedule


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_predictions_jsonl(path: Path, runs: list[RunSummary]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for run in runs:
            verdict = run.verdict
            ranks = (
                []
                if (not verdict or verdict.is_abstained or run.status == "failed")
                else verdict.ranked_services
            )
            payload = {
                "case_id": run.case_id,
                "ranks": ranks,
                "reasoning": verdict.rationale if verdict else run.error_details,
                "model": run.model_id,
                "usage": {
                    "input_tokens": run.usage.input_tokens,
                    "output_tokens": run.usage.output_tokens,
                    "cost_usd": run.usage.estimated_cost_usd,
                    "wall_time_s": round(run.wall_time_ms / 1000.0, 3),
                    "tool_calls": run.usage.tool_calls,
                },
                "faultline": {
                    "run_id": run.run_id,
                    "status": run.status,
                    "is_fixture": run.is_fixture,
                    "decision": verdict.decision if verdict else "failed",
                    "is_degraded": verdict.is_degraded if verdict else False,
                    "is_abstained": verdict.is_abstained if verdict else True,
                    "failure_injection": run.failure_injection.model_dump(),
                },
            }
            f.write(json.dumps(payload) + "\n")


async def run_benchmark_suite(
    *,
    settings: Settings,
    out_dir: Path,
    provider_name: str,
    model_id: Optional[str] = None,
    dataset_revision: str = "zenodo-14590730 / RCAEval-1.12.3",
    max_cases: Optional[int] = None,
) -> dict[str, Any]:
    """Run all four benchmark configurations plus invalid-evidence and resume demos."""
    if (provider_name or settings.provider) == "ollama":
        raise ValueError("The four-configuration benchmark is fixture-only. Use a single-agent UI investigation for local AI.")
    tasks_dir = settings.resolve_path(settings.tasks_dir)
    answers_path = settings.resolve_path(settings.answers_path)
    cohort_path = settings.resolve_path(settings.cohort_path)

    cohort = build_and_freeze_cohort(
        tasks_dir=tasks_dir,
        answers_path=answers_path,
        cohort_path=cohort_path,
        dataset_revision=dataset_revision,
    )
    scored_ids = list(cohort["scored_case_ids"])
    if max_cases is not None:
        scored_ids = scored_ids[:max_cases]

    answers = load_answers(str(answers_path))
    answers_by_case = {a["case_id"]: a for a in answers}

    provider = build_provider(
        settings, provider_override=provider_name, model_override=model_id
    )
    store = RunStore(settings.resolve_path(settings.db_path))
    await store.init()

    failure_off = deterministic_failure_schedule(scored_ids, recovery_enabled=False)
    failure_on = deterministic_failure_schedule(scored_ids, recovery_enabled=True)

    configs: list[tuple[str, str, dict[str, FailureInjectionConfig]]] = [
        ("single_agent_baseline", "single_agent", {cid: FailureInjectionConfig() for cid in scored_ids}),
        ("multi_agent_healthy", "multi_agent", {cid: FailureInjectionConfig() for cid in scored_ids}),
        ("multi_agent_failure_no_recovery", "multi_agent", failure_off),
        ("multi_agent_failure_recovery", "multi_agent", failure_on),
    ]

    all_summaries: list[dict[str, Any]] = []
    all_per_case: list[dict[str, Any]] = []
    traces_root = out_dir / "traces"
    traces_root.mkdir(parents=True, exist_ok=True)

    for cfg_name, arch, f_map in configs:
        cfg_runs: list[RunSummary] = []
        cfg_trace_dir = traces_root / cfg_name
        cfg_trace_dir.mkdir(parents=True, exist_ok=True)

        for cid in scored_ids:
            run_summary = await execute_run(
                case_id=cid,
                settings=settings,
                store=store,
                provider=provider,
                architecture=arch,
                failure_config=f_map[cid],
            )
            cfg_runs.append(run_summary)
            (cfg_trace_dir / f"{cid}.json").write_text(
                run_summary.model_dump_json(indent=2), encoding="utf-8"
            )

        _write_predictions_jsonl(out_dir / cfg_name / "predictions.jsonl", cfg_runs)
        summary_row, case_rows = score_configuration(
            config_name=cfg_name,
            runs=cfg_runs,
            answers_by_case=answers_by_case,
            scored_case_ids=scored_ids,
        )
        all_summaries.append(summary_row)
        all_per_case.extend(case_rows)

    # Verification demos (invalid output rejection + checkpoint resume) on first scored case
    demo_case = scored_ids[0]
    invalid_demo = await execute_run(
        case_id=demo_case,
        settings=settings,
        store=store,
        provider=provider,
        architecture="multi_agent",
        failure_config=FailureInjectionConfig(
            target_node="metrics",
            mode="invalid_output",
            invalid_variant="nonexistent_evidence_id",
            recovery_enabled=True,
        ),
        max_reinvestigations=1,
    )
    (traces_root / "demo_invalid_evidence.json").write_text(
        invalid_demo.model_dump_json(indent=2), encoding="utf-8"
    )

    interrupted_demo = await execute_run(
        case_id=demo_case,
        settings=settings,
        store=store,
        provider=provider,
        architecture="multi_agent",
        failure_config=FailureInjectionConfig(
            target_node="logs",
            mode="interruption",
            recovery_enabled=True,
            clear_on_resume=True,
        ),
    )
    resumed_demo = await resume_run(
        run_id=interrupted_demo.run_id,
        settings=settings,
        store=store,
        provider=provider,
        clear_interruption=True,
    )
    (traces_root / "demo_checkpoint_resume.json").write_text(
        resumed_demo.model_dump_json(indent=2), encoding="utf-8"
    )

    # Flatten metrics.csv cleanly
    metrics_rows: list[dict[str, Any]] = []
    for s in all_summaries:
        flat = dict(s)
        pw = flat.pop("per_worker_mean_latency_ms", {})
        flat["metrics_worker_mean_ms"] = pw.get("metrics")
        flat["logs_worker_mean_ms"] = pw.get("logs")
        flat["traces_worker_mean_ms"] = pw.get("traces")
        metrics_rows.append(flat)

    _write_csv(out_dir / "metrics.csv", metrics_rows)
    _write_csv(out_dir / "per_case.csv", all_per_case)

    manifest = {
        "generated_at": utc_now_iso(),
        "benchmark_mode": "fixture_dry_run" if provider.is_fixture else "real_ollama",
        "is_fixture": provider.is_fixture,
        "provider": provider.provider_name,
        "model_id": provider.model_id,
        "temperature": 0.0,
        "dataset": cohort["dataset"],
        "dataset_revision": cohort["dataset_revision"],
        "full_dataset_n_cases": cohort["full_dataset_n_cases"],
        "scored_case_ids": scored_ids,
        "dev_case_ids": cohort["dev_case_ids"],
        "budgets": {
            "worker_timeout_s": settings.worker_timeout_s,
            "planner_timeout_s": settings.planner_timeout_s,
            "judge_timeout_s": settings.judge_timeout_s,
            "max_attempts": settings.max_attempts,
            "max_reinvestigations": settings.max_reinvestigations,
            "recursion_limit": settings.recursion_limit,
            "max_tool_calls_per_run": settings.max_tool_calls_per_run,
            "max_llm_calls_per_run": settings.max_llm_calls_per_run,
        },
        "package_versions": _package_versions(),
        "demos": {
            "invalid_evidence": {
                "case_id": demo_case,
                "run_id": invalid_demo.run_id,
                "status": invalid_demo.status,
                "validation_events": [
                    e.message for e in invalid_demo.events if e.event_type == "validation_failed"
                ],
                "recovered_round": invalid_demo.verdict.round_num if invalid_demo.verdict else None,
            },
            "checkpoint_resume": {
                "case_id": demo_case,
                "run_id": interrupted_demo.run_id,
                "thread_id": interrupted_demo.thread_id,
                "interrupted_status": interrupted_demo.status,
                "resumed_status": resumed_demo.status,
                "reused_nodes": resumed_demo.reused_nodes,
                "resumed_executed_nodes": resumed_demo.executed_nodes,
            },
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    bundle = {
        "manifest": manifest,
        "cohort": cohort,
        "metrics": all_summaries,
        "per_case": all_per_case,
    }
    (out_dir / "summary.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FaultLine benchmark evaluation")
    parser.add_argument("--provider", choices=["fixture", "ollama"], default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--out", default="eval/results")
    parser.add_argument("--max-cases", type=int, default=None)
    args = parser.parse_args()

    settings = get_settings()
    provider_name = args.provider or settings.provider
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = settings.resolve_path(out_dir)

    bundle = asyncio.run(
        run_benchmark_suite(
            settings=settings,
            out_dir=out_dir,
            provider_name=provider_name,
            model_id=args.model,
            max_cases=args.max_cases,
        )
    )
    print(f"Benchmark completed ({bundle['manifest']['benchmark_mode']}) -> {out_dir}")
    for row in bundle["metrics"]:
        print(
            f"  {row['config']:34s} | AC@1={row['ac_at_1']:.3f} | AC@3={row['ac_at_3']:.3f} "
            f"| Done={row['completion_rate']:.2f} | Abst={row['abstention_rate']:.2f} "
            f"| Retries={row['total_retries']} | ValFail={row['evidence_validation_failures']} "
            f"| MeanMs={row['mean_latency_ms']:.1f}"
        )


if __name__ == "__main__":
    main()
