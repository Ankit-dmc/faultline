"""Independent deterministic validation of planner, workers, evidence IDs, and judge."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from RCAEval.benchmark.scoring import to_service

from faultline.schemas import (
    BlindCaseSummary,
    EvidenceRecord,
    JudgeLLMOutput,
    JudgeVerdict,
    NumericCheckResult,
    PlannerOutput,
    ValidationReport,
    WorkerReport,
    WorkerRole,
)

_PREMATURE_DIAGNOSIS_PHRASES = (
    "root cause is definitely",
    "confirmed root cause:",
    "final diagnosis:",
)


def normalize_candidate_to_service(candidate: str) -> str:
    """Normalize either `<service>` or `<service>_<indicator>` to `<service>`."""
    return to_service(candidate.strip().lower())


def is_valid_candidate(
    candidate: str, candidate_services: set[str], candidate_indicators: set[str]
) -> bool:
    """Verify candidate against RCAEval's blind task vocabulary."""
    norm = candidate.strip().lower()
    if not norm:
        return False
    if norm in candidate_services or norm in candidate_indicators:
        return True
    return False


def validate_planner_output(
    plan: PlannerOutput, summary: BlindCaseSummary
) -> list[str]:
    """Validate Planner plan completeness and non-premature diagnosis."""
    errors: list[str] = []
    avail = set(summary.available_modalities)
    cand_set = set(summary.candidate_services)

    # Normal benchmark requires inspecting every available modality
    if "metrics" in avail and not plan.metrics_plan.enabled:
        errors.append("Planner silently omitted available 'metrics' modality")
    if ("logs" in avail or "logts" in avail) and not plan.logs_plan.enabled:
        errors.append("Planner silently omitted available 'logs' modality")
    if (
        "traces" in avail or "tracets_lat" in avail or "tracets_err" in avail
    ) and not plan.traces_plan.enabled:
        errors.append("Planner silently omitted available 'traces' modality")

    summary_lower = plan.incident_summary.lower()
    for phrase in _PREMATURE_DIAGNOSIS_PHRASES:
        if phrase in summary_lower:
            errors.append(f"Planner diagnosed prematurely ({phrase!r})")

    for directive in (plan.metrics_plan, plan.logs_plan, plan.traces_plan):
        bad_svcs = [s for s in directive.priority_services if s.lower() not in cand_set]
        if bad_svcs:
            errors.append(
                f"Planner {directive.modality} priority_services contains unknown services: {bad_svcs}"
            )
    return errors


def validate_worker_report(
    report: WorkerReport,
    evidence_map: dict[str, EvidenceRecord],
    candidate_services: set[str],
    candidate_indicators: set[str],
) -> tuple[list[str], list[NumericCheckResult]]:
    """Deterministically verify candidate names, evidence IDs, and tool-derived numbers."""
    errors: list[str] = []
    numeric_checks: list[NumericCheckResult] = []

    if report.status in ("failed", "interrupted"):
        return errors, numeric_checks

    if not report.candidate_services:
        errors.append(f"{report.role}: candidate_services is empty")

    for cand in report.candidate_services:
        if not is_valid_candidate(cand, candidate_services, candidate_indicators):
            errors.append(
                f"{report.role}: candidate {cand!r} is not in candidate_services or candidate_indicators"
            )

    if not report.evidence_ids:
        errors.append(f"{report.role}: must cite at least one evidence_id")

    for ev_id in report.evidence_ids:
        if ev_id not in evidence_map:
            errors.append(f"{report.role}: cited nonexistent evidence_id {ev_id!r}")

    if not report.observations:
        errors.append(f"{report.role}: observations list is empty")

    for obs in report.observations:
        if obs.evidence_id not in evidence_map:
            errors.append(
                f"{report.role}: observation cites nonexistent evidence_id {obs.evidence_id!r}"
            )
        for svc in obs.services:
            if not is_valid_candidate(svc, candidate_services, candidate_indicators):
                errors.append(
                    f"{report.role}: observation references unknown service {svc!r}"
                )
        if obs.numeric_claim is not None:
            nc = obs.numeric_claim
            ev = evidence_map.get(nc.evidence_id)
            if ev is None:
                errors.append(
                    f"{report.role}: numeric_claim cites nonexistent evidence_id {nc.evidence_id!r}"
                )
                numeric_checks.append(
                    NumericCheckResult(
                        worker_role=report.role,
                        evidence_id=nc.evidence_id,
                        fact_key=nc.fact_key,
                        claimed_value=nc.claimed_value,
                        actual_value=None,
                        passed=False,
                        reason="Referenced evidence_id does not exist",
                    )
                )
                continue
            if nc.fact_key not in ev.numeric_facts:
                errors.append(
                    f"{report.role}: numeric_claim fact_key {nc.fact_key!r} not in {nc.evidence_id} facts"
                )
                numeric_checks.append(
                    NumericCheckResult(
                        worker_role=report.role,
                        evidence_id=nc.evidence_id,
                        fact_key=nc.fact_key,
                        claimed_value=nc.claimed_value,
                        actual_value=None,
                        passed=False,
                        reason=f"fact_key {nc.fact_key!r} missing from tool output",
                    )
                )
                continue
            actual = ev.numeric_facts[nc.fact_key]
            tol = max(1e-3, 0.02 * abs(actual))
            passed = abs(nc.claimed_value - actual) <= tol
            reason = (
                "matches tool output"
                if passed
                else f"claimed {nc.claimed_value} != actual {actual} (tol={tol:.4g})"
            )
            if not passed:
                errors.append(f"{report.role}: numeric mismatch on {nc.fact_key}: {reason}")
            numeric_checks.append(
                NumericCheckResult(
                    worker_role=report.role,
                    evidence_id=nc.evidence_id,
                    fact_key=nc.fact_key,
                    claimed_value=nc.claimed_value,
                    actual_value=actual,
                    passed=passed,
                    reason=reason,
                )
            )

    return errors, numeric_checks


def latest_reports_by_role(reports: list[WorkerReport]) -> dict[WorkerRole, WorkerReport]:
    """Keep the most recent report per worker role."""
    latest: dict[WorkerRole, WorkerReport] = {}
    for rep in reports:
        prev = latest.get(rep.role)
        if prev is None or (rep.round_num, rep.attempt) >= (prev.round_num, prev.attempt):
            latest[rep.role] = rep
    return latest


def aggregate_evidence(
    round_num: int,
    summary: BlindCaseSummary,
    worker_reports: list[WorkerReport],
    evidence_records: list[EvidenceRecord],
    candidate_indicators: list[str],
) -> tuple[list[WorkerReport], ValidationReport]:
    """Deterministically validate all worker reports and compute grounded candidate scores."""
    evidence_map = {e.evidence_id: e for e in evidence_records}
    cand_services = set(summary.candidate_services)
    cand_indicators = {c.lower() for c in candidate_indicators}

    latest = latest_reports_by_role(worker_reports)
    updated_reports: list[WorkerReport] = []
    valid_workers: list[WorkerRole] = []
    rejected_workers: dict[str, list[str]] = {}
    failed_workers: dict[str, str] = {}
    numeric_checks: list[NumericCheckResult] = []
    validated_ev_ids: set[str] = set()
    top1_by_worker: dict[str, str] = {}

    for role in ("metrics", "logs", "traces"):
        rep = latest.get(role)  # type: ignore[arg-type]
        if rep is None:
            failed_workers[role] = "No worker report produced"
            continue
        if rep.status in ("failed", "interrupted"):
            failed_workers[role] = rep.error_details or f"Worker status={rep.status}"
            updated_reports.append(rep)
            continue

        errs, checks = validate_worker_report(
            rep, evidence_map, cand_services, cand_indicators
        )
        numeric_checks.extend(checks)
        if errs:
            rejected = rep.model_copy(
                update={
                    "status": "rejected",
                    "validation_passed": False,
                    "validation_errors": errs,
                    "error_details": "; ".join(errs),
                }
            )
            rejected_workers[role] = errs
            updated_reports.append(rejected)
        else:
            valid_workers.append(role)  # type: ignore[arg-type]
            for eid in rep.evidence_ids:
                if eid in evidence_map:
                    validated_ev_ids.add(eid)
            if rep.candidate_services:
                top1_by_worker[role] = normalize_candidate_to_service(
                    rep.candidate_services[0]
                )
            updated_reports.append(
                rep.model_copy(update={"validation_passed": True, "validation_errors": []})
            )

    missing_modalities = sorted(
        set(failed_workers.keys()) | set(rejected_workers.keys())
    )

    # Deterministic Reciprocal Rank Fusion over validated worker rankings (NOT LLM opinion)
    rrf_scores: dict[str, float] = defaultdict(float)
    for rep in updated_reports:
        if rep.validation_passed and rep.status == "succeeded":
            seen: set[str] = set()
            for rank_idx, cand in enumerate(rep.candidate_services, start=1):
                svc = normalize_candidate_to_service(cand)
                if svc in cand_services and svc not in seen:
                    rrf_scores[svc] += 1.0 / (rank_idx + 1.0)
                    seen.add(svc)

    evidence_based_candidates = [
        svc for svc, _ in sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)
    ]
    conflicting = len(set(top1_by_worker.values())) > 1

    notes: list[str] = []
    if failed_workers:
        notes.append(f"Failed workers: {', '.join(sorted(failed_workers))}")
    if rejected_workers:
        notes.append(f"Rejected workers (validation): {', '.join(sorted(rejected_workers))}")
    if conflicting:
        notes.append(f"Conflicting worker top-1 hypotheses: {top1_by_worker}")

    report = ValidationReport(
        round_num=round_num,
        valid_workers=valid_workers,
        rejected_workers=rejected_workers,
        failed_workers=failed_workers,
        missing_modalities=missing_modalities,
        validated_evidence_ids=sorted(validated_ev_ids),
        numeric_checks=numeric_checks,
        candidate_vocabulary_ok=len(rejected_workers) == 0,
        evidence_based_candidates=evidence_based_candidates,
        conflicting_hypotheses=conflicting,
        summary_notes=notes,
    )
    return updated_reports, report


def audit_judge_verdict(
    judge_out: JudgeLLMOutput,
    validation: ValidationReport,
    evidence_map: dict[str, EvidenceRecord],
    candidate_services: set[str],
    candidate_indicators: set[str],
    remaining_reinvestigations: int,
    round_num: int,
    attempt: int = 1,
) -> JudgeVerdict:
    """Independently verify Judge output against evidence, candidate vocab, and budgets."""
    unverified_claims: list[str] = []

    valid_ranked: list[str] = []
    for c in judge_out.ranked_services:
        norm = c.strip().lower()
        if is_valid_candidate(norm, candidate_services, candidate_indicators):
            if norm not in valid_ranked:
                valid_ranked.append(norm)
        else:
            unverified_claims.append(f"Dropped out-of-vocabulary candidate {c!r}")

    verified_eids: list[str] = []
    valid_eid_set = set(validation.validated_evidence_ids)
    for eid in judge_out.cited_evidence_ids:
        if eid in valid_eid_set and eid in evidence_map:
            verified_eids.append(eid)
        else:
            unverified_claims.append(
                f"Judge cited unvalidated/nonexistent evidence_id {eid!r}"
            )

    unavailable = list(judge_out.unavailable_evidence)
    for role, reason in validation.failed_workers.items():
        tag = f"{role}: {reason}"
        if tag not in unavailable:
            unavailable.append(tag)
    for role, errs in validation.rejected_workers.items():
        tag = f"{role} (rejected): {'; '.join(errs)}"
        if tag not in unavailable:
            unavailable.append(tag)

    uncertainties = list(judge_out.uncertainties)
    decision: str = judge_out.decision
    targets = list(judge_out.reinvestigate_targets)

    # Enforce finite routing & insufficient-evidence abstention
    if decision == "reinvestigate":
        if remaining_reinvestigations <= 0 or not targets:
            uncertainties.append(
                "Re-investigation budget exhausted or no targets specified; resolving from available evidence"
            )
            decision = "degraded" if (validation.valid_workers and valid_ranked) else "abstain"
            targets = []

    # Never allow an ungrounded conclusive verdict when zero valid workers or zero verified evidence exist
    if decision in ("accept", "degraded"):
        if not validation.valid_workers or not valid_ranked or not verified_eids:
            uncertainties.append(
                "Insufficient validated evidence or candidate rankings; enforcing abstention"
            )
            decision = "abstain"
            valid_ranked = []

    # Mark degraded explicitly whenever any modality failed or was rejected
    is_degraded = False
    if decision in ("accept", "degraded") and validation.missing_modalities:
        decision = "degraded"
        is_degraded = True
        if not any("degraded" in u.lower() for u in uncertainties):
            uncertainties.append(
                f"Diagnosis is degraded due to unavailable modalities: {', '.join(validation.missing_modalities)}"
            )

    is_abstained = decision == "abstain"
    if is_abstained:
        valid_ranked = []

    return JudgeVerdict(
        decision=decision,  # type: ignore[arg-type]
        round_num=round_num,
        attempt=attempt,
        ranked_services=valid_ranked,
        cited_evidence_ids=list(judge_out.cited_evidence_ids),
        verified_evidence_ids=verified_eids,
        unverified_claims=unverified_claims,
        unavailable_evidence=unavailable,
        uncertainties=uncertainties,
        reinvestigate_targets=targets,
        reinvestigate_focus=judge_out.reinvestigate_focus,
        rationale=judge_out.rationale,
        confidence=0.0 if is_abstained else min(judge_out.confidence, 0.72 if is_degraded else 1.0),
        is_degraded=is_degraded,
        is_abstained=is_abstained,
    )
