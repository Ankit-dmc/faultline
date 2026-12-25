"""Independent scoring against RCAEval's true labels (never via LLM judge)."""

from __future__ import annotations

import math
from statistics import mean
from typing import Any

from RCAEval.agent.predictions import load_answers, rank_of
from RCAEval.benchmark.evaluation import Evaluator
from RCAEval.benchmark.scoring import service_ranks
from RCAEval.classes.graph import Node

from faultline.schemas import RunSummary


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo))


def score_configuration(
    *,
    config_name: str,
    runs: list[RunSummary],
    answers_by_case: dict[str, dict[str, Any]],
    scored_case_ids: list[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score a set of RunSummary objects strictly on scored_case_ids.

    - Denominator for overall accuracy is len(scored_case_ids) (never full 90 if cohort=12).
    - Abstentions and failures count as misses (empty ranking) for overall AC@k.
    - Separately reports accuracy among answered cases.
    """
    if not scored_case_ids:
        raise ValueError("scored_case_ids cannot be empty")

    runs_by_case = {r.case_id: r for r in runs}
    evaluator = Evaluator(max_k=5)
    per_case_rows: list[dict[str, Any]] = []

    answered_hits_1 = 0
    answered_hits_3 = 0
    n_answered = 0
    n_completed = 0
    n_abstained = 0
    n_failed = 0
    n_degraded = 0
    n_recovered = 0
    n_failure_injected = 0
    incorrect_confident_under_failure = 0
    validation_failures_total = 0

    latencies_ms: list[float] = []
    worker_latencies: dict[str, list[float]] = {"metrics": [], "logs": [], "traces": []}
    total_retries = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_tokens = 0
    total_tool_calls = 0
    total_llm_calls = 0
    costs: list[float] = []
    is_fixture = False

    for case_id in scored_case_ids:
        ans = answers_by_case[case_id]
        run = runs_by_case.get(case_id)
        true_service = ans["service"]
        true_node = Node(true_service, "unknown")

        if run is None:
            ranks: list[str] = []
            s_ranks = []
            evaluator.add_case(
                ranks=[],
                answer=true_node,
                n_candidates=ans["n_candidate_services"],
                answer_in_candidates=ans["answer_in_candidates"],
            )
            n_failed += 1
            per_case_rows.append(
                {
                    "config": config_name,
                    "case_id": case_id,
                    "fault": ans["fault"],
                    "true_service": true_service,
                    "status": "missing",
                    "decision": "missing",
                    "top_1": "",
                    "top_3": "",
                    "service_rank": None,
                    "hit_at_1": False,
                    "hit_at_3": False,
                    "abstained": False,
                    "degraded": False,
                    "retries": 0,
                    "validation_failures": 0,
                    "wall_time_ms": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "tool_calls": 0,
                    "llm_calls": 0,
                    "estimated_cost_usd": None,
                }
            )
            continue

        is_fixture = is_fixture or run.is_fixture
        verdict = run.verdict
        is_abstained = (verdict.is_abstained if verdict else True) or run.status == "abstained"
        is_failed = run.status == "failed"
        is_degraded = (verdict.is_degraded if verdict else False) or run.status == "degraded"
        raw_ranks = [] if (is_abstained or is_failed or not verdict) else list(verdict.ranked_services)
        s_ranks = service_ranks(raw_ranks)
        s_rank = rank_of(true_node, s_ranks)

        evaluator.add_case(
            ranks=s_ranks,
            answer=true_node,
            n_candidates=ans["n_candidate_services"],
            answer_in_candidates=ans["answer_in_candidates"],
        )

        if run.status in ("succeeded", "degraded"):
            n_completed += 1
        if is_abstained and not is_failed:
            n_abstained += 1
        if is_failed:
            n_failed += 1
        if is_degraded:
            n_degraded += 1

        answered = not is_abstained and not is_failed and len(s_ranks) > 0
        hit1 = s_rank == 1
        hit3 = s_rank is not None and s_rank <= 3
        if answered:
            n_answered += 1
            if hit1:
                answered_hits_1 += 1
            if hit3:
                answered_hits_3 += 1

        # Retries & validation failures
        case_retries = 0
        if run.planner and run.planner.attempt > 1:
            case_retries += run.planner.attempt - 1
        for rep in run.worker_reports:
            if rep.attempt > 1 and rep.status == "succeeded":
                case_retries += rep.attempt - 1
            if rep.role in worker_latencies and rep.duration_ms > 0:
                worker_latencies[rep.role].append(float(rep.duration_ms))
        if verdict and verdict.attempt > 1:
            case_retries += verdict.attempt - 1
        # Also count retry events directly if error exhausted retries
        retry_events = sum(1 for e in run.events if e.event_type == "node_retrying")
        case_retries = max(case_retries, retry_events)
        total_retries += case_retries

        case_val_failures = len(run.validation.rejected_workers) if run.validation else 0
        if verdict:
            case_val_failures += len(verdict.unverified_claims)
        validation_failures_total += case_val_failures

        has_fault = run.failure_injection.mode != "none"
        if has_fault:
            n_failure_injected += 1
            if run.status in ("succeeded", "degraded"):
                n_recovered += 1
            if (
                answered
                and not hit1
                and not is_degraded
                and (verdict is not None and verdict.confidence >= 0.7)
            ):
                incorrect_confident_under_failure += 1

        latencies_ms.append(float(run.wall_time_ms))
        total_input_tokens += run.usage.input_tokens
        total_output_tokens += run.usage.output_tokens
        total_tokens += run.usage.total_tokens
        total_tool_calls += run.usage.tool_calls
        total_llm_calls += run.usage.llm_calls
        if run.usage.estimated_cost_usd is not None:
            costs.append(run.usage.estimated_cost_usd)

        per_case_rows.append(
            {
                "config": config_name,
                "case_id": case_id,
                "fault": ans["fault"],
                "true_service": true_service,
                "status": run.status,
                "decision": verdict.decision if verdict else "none",
                "top_1": s_ranks[0].entity if s_ranks else "",
                "top_3": ",".join(n.entity for n in s_ranks[:3]),
                "service_rank": s_rank,
                "hit_at_1": hit1,
                "hit_at_3": hit3,
                "abstained": is_abstained,
                "degraded": is_degraded,
                "retries": case_retries,
                "validation_failures": case_val_failures,
                "wall_time_ms": run.wall_time_ms,
                "input_tokens": run.usage.input_tokens,
                "output_tokens": run.usage.output_tokens,
                "tool_calls": run.usage.tool_calls,
                "llm_calls": run.usage.llm_calls,
                "estimated_cost_usd": run.usage.estimated_cost_usd,
            }
        )

    n = len(scored_case_ids)
    summary = {
        "config": config_name,
        "is_fixture": is_fixture,
        "is_subset_benchmark": True,
        "n_cases": n,
        "n_answered": n_answered,
        "n_completed": n_completed,
        "n_abstained": n_abstained,
        "n_failed": n_failed,
        "n_degraded": n_degraded,
        "ac_at_1": round(evaluator.accuracy_service(1) or 0.0, 4),
        "ac_at_3": round(evaluator.accuracy_service(3) or 0.0, 4),
        "ac_at_5": round(evaluator.accuracy_service(5) or 0.0, 4),
        "avg_at_5": round(evaluator.average_service(5) or 0.0, 4),
        "ac_at_1_answered": round(answered_hits_1 / n_answered, 4) if n_answered else None,
        "ac_at_3_answered": round(answered_hits_3 / n_answered, 4) if n_answered else None,
        "completion_rate": round(n_completed / n, 4),
        "abstention_rate": round(n_abstained / n, 4),
        "failure_rate": round(n_failed / n, 4),
        "error_recovery_rate": (
            round(n_recovered / n_failure_injected, 4) if n_failure_injected else None
        ),
        "incorrect_confident_under_failure": incorrect_confident_under_failure,
        "evidence_validation_failures": validation_failures_total,
        "mean_latency_ms": round(mean(latencies_ms), 2) if latencies_ms else 0.0,
        "p95_latency_ms": round(_percentile(latencies_ms, 0.95), 2),
        "per_worker_mean_latency_ms": {
            role: round(mean(vals), 2) if vals else None
            for role, vals in worker_latencies.items()
        },
        "total_retries": total_retries,
        "mean_retries": round(total_retries / n, 3),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens": total_tokens,
        "total_tool_calls": total_tool_calls,
        "total_llm_calls": total_llm_calls,
        "total_estimated_cost_usd": round(sum(costs), 6) if costs else None,
    }
    return summary, per_case_rows
