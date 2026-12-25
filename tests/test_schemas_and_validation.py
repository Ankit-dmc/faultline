"""Tests for Planner/Worker validation, evidence ID checking, and numeric verification."""

from __future__ import annotations

from faultline.agents.validator import (
    aggregate_evidence,
    audit_judge_verdict,
    validate_planner_output,
    validate_worker_report,
)
from faultline.schemas import (
    BlindCaseSummary,
    EvidenceObservation,
    EvidenceRecord,
    JudgeLLMOutput,
    NumericClaim,
    PlannerOutput,
    WorkerDirective,
    WorkerReport,
    utc_now_iso,
)


def _sample_summary() -> BlindCaseSummary:
    return BlindCaseSummary(
        case_id="re2-ob-0001",
        dataset="re2-ob",
        system="Online Boutique",
        inject_time=1700000600,
        window_start=1700000000,
        window_end=1700001200,
        available_modalities=["logs", "logts", "metrics", "traces", "tracets_err", "tracets_lat"],
        candidate_services=["frontend", "checkoutservice", "cartservice"],
        n_candidate_metrics=10,
    )


def _directive(mod: str, enabled: bool = True) -> WorkerDirective:
    return WorkerDirective(
        modality=mod,  # type: ignore[arg-type]
        enabled=enabled,
        focus_questions=[f"Inspect {mod}"],
        priority_services=[],
        suggested_tools=["rank_anomalies"],
    )


def test_planner_rejects_omitted_modality_and_premature_diagnosis() -> None:
    summary = _sample_summary()
    bad_plan = PlannerOutput(
        incident_summary="Root cause is definitely checkoutservice before looking.",
        available_modalities=summary.available_modalities,
        metrics_plan=_directive("metrics", enabled=True),
        logs_plan=_directive("logs", enabled=False),
        traces_plan=_directive("traces", enabled=True),
    )
    errors = validate_planner_output(bad_plan, summary)
    assert any("logs" in e for e in errors)
    assert any("prematurely" in e for e in errors)


def test_worker_validation_checks_candidate_vocab_evidence_ids_and_numbers() -> None:
    ev = EvidenceRecord(
        evidence_id="ev-metrics-r1-a1-01",
        worker_role="metrics",
        round_num=1,
        attempt=1,
        tool_name="get_metric",
        numeric_facts={"metric.checkoutservice_cpu.after_mean": 88.0},
        referenced_services=["checkoutservice"],
    )
    ev_map = {ev.evidence_id: ev}
    cands = {"frontend", "checkoutservice", "cartservice"}
    inds = {"checkoutservice_cpu", "frontend_cpu"}

    good_report = WorkerReport(
        role="metrics",
        round_num=1,
        status="succeeded",
        attempt=1,
        started_at=utc_now_iso(),
        finished_at=utc_now_iso(),
        duration_ms=10,
        candidate_services=["checkoutservice"],
        evidence_ids=[ev.evidence_id],
        observations=[
            EvidenceObservation(
                evidence_id=ev.evidence_id,
                statement="CPU jumped to 88.0",
                services=["checkoutservice"],
                numeric_claim=NumericClaim(
                    evidence_id=ev.evidence_id,
                    fact_key="metric.checkoutservice_cpu.after_mean",
                    claimed_value=88.0,
                    service="checkoutservice",
                ),
            )
        ],
    )
    errs, checks = validate_worker_report(good_report, ev_map, cands, inds)
    assert errs == []
    assert len(checks) == 1 and checks[0].passed

    bad_vocab = good_report.model_copy(update={"candidate_services": ["madeupservice"]})
    errs_v, _ = validate_worker_report(bad_vocab, ev_map, cands, inds)
    assert any("madeupservice" in e for e in errs_v)

    bad_eid = good_report.model_copy(update={"evidence_ids": ["ev-missing-999"]})
    errs_e, _ = validate_worker_report(bad_eid, ev_map, cands, inds)
    assert any("ev-missing-999" in e for e in errs_e)

    tampered_num = good_report.model_copy(
        update={
            "observations": [
                EvidenceObservation(
                    evidence_id=ev.evidence_id,
                    statement="Tampered value",
                    services=["checkoutservice"],
                    numeric_claim=NumericClaim(
                        evidence_id=ev.evidence_id,
                        fact_key="metric.checkoutservice_cpu.after_mean",
                        claimed_value=420.5,
                        service="checkoutservice",
                    ),
                )
            ]
        }
    )
    errs_n, checks_n = validate_worker_report(tampered_num, ev_map, cands, inds)
    assert errs_n
    assert checks_n and not checks_n[0].passed


def test_judge_audit_enforces_abstain_when_evidence_insufficient() -> None:
    summary = _sample_summary()
    _, val = aggregate_evidence(
        round_num=1,
        summary=summary,
        worker_reports=[],
        evidence_records=[],
        candidate_indicators=[],
    )
    overconfident_judge = JudgeLLMOutput(
        decision="accept",
        ranked_services=["checkoutservice"],
        cited_evidence_ids=["ev-fake-1"],
        rationale="Guessing without evidence",
        confidence=0.9,
    )
    verdict = audit_judge_verdict(
        judge_out=overconfident_judge,
        validation=val,
        evidence_map={},
        candidate_services=set(summary.candidate_services),
        candidate_indicators=set(),
        remaining_reinvestigations=0,
        round_num=1,
    )
    assert verdict.decision == "abstain"
    assert verdict.is_abstained is True
    assert verdict.ranked_services == []
    assert verdict.unverified_claims
