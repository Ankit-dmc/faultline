"""Explicitly labeled offline deterministic fixture provider.

Used ONLY for automated testing, failure-injection verification, and UI demos
without an API key. Never presented as Gemini output or real benchmark scores.
It inspects only blind CaseToolkit evidence outputs (never ground truth).
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any

from RCAEval.benchmark.scoring import to_service

from faultline.agents.validator import normalize_candidate_to_service
from faultline.schemas import (
    BlindCaseSummary,
    EvidenceObservation,
    EvidenceRecord,
    JudgeLLMOutput,
    NumericClaim,
    PlannerOutput,
    UsageStats,
    ValidationReport,
    WorkerDirective,
    WorkerLLMOutput,
    WorkerReport,
    WorkerRole,
)


def _score_services_from_records(
    records: list[EvidenceRecord], candidate_services: set[str]
) -> dict[str, float]:
    """Deterministically aggregate anomaly scores from blind tool outputs."""
    scores: dict[str, float] = defaultdict(float)
    for rec in records:
        if not rec.ok:
            continue
        if rec.tool_name == "rank_anomalies":
            for idx, item in enumerate(rec.result.get("ranked", [])[:15], start=1):
                svc = to_service(str(item.get("name", "")).lower())
                val = float(item.get("score", 0.0) or 0.0)
                if svc in candidate_services and val > 0:
                    scores[svc] += min(val, 50.0) / idx
        elif rec.tool_name == "get_metric":
            name = str(rec.result.get("name", "")).lower()
            svc = to_service(name)
            if svc in candidate_services:
                delta = abs(float(rec.numeric_facts.get("delta_mean", 0.0)))
                ratio = float(rec.numeric_facts.get("ratio_mean", 1.0))
                scores[svc] += min(max(ratio - 1.0, 0.0) * 3.0 + (0.5 if delta > 0 else 0.0), 10.0)
        elif rec.tool_name == "search_logs":
            for grp in rec.result.get("groups", [])[:10]:
                svc = str(grp.get("service", "")).lower()
                if svc in candidate_services:
                    delta = max(0, int(grp.get("after", 0)) - int(grp.get("before", 0)))
                    scores[svc] += min(delta / 5.0, 8.0)
        elif rec.tool_name == "trace_summary":
            for idx, row in enumerate(rec.result.get("rows", [])[:10], start=1):
                svc = str(row.get("service", "")).lower()
                if svc in candidate_services:
                    chg = max(0.0, float(row.get("change", 0.0) or 0.0))
                    scores[svc] += min(chg, 15.0) / idx
    return scores


def _first_numeric_claim(rec: EvidenceRecord, service: str) -> NumericClaim | None:
    if not rec.numeric_facts:
        return None
    for key, val in rec.numeric_facts.items():
        if service and service in key.lower():
            return NumericClaim(
                evidence_id=rec.evidence_id,
                fact_key=key,
                claimed_value=float(val),
                service=service,
            )
    first_key, first_val = next(iter(rec.numeric_facts.items()))
    return NumericClaim(
        evidence_id=rec.evidence_id,
        fact_key=first_key,
        claimed_value=float(first_val),
        service=service,
    )


class FixtureProvider:
    """Offline deterministic provider operating purely on blind tool outputs."""

    provider_name: str = "fixture"
    model_id: str = "offline-deterministic-fixture"
    is_fixture: bool = True

    def _usage(self, llm_calls: int = 1) -> UsageStats:
        return UsageStats(
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            llm_calls=llm_calls,
            tool_calls=0,
            estimated_cost_usd=0.0,
            is_fixture=True,
            model_id=self.model_id,
        )

    async def generate_planner(
        self, summary: BlindCaseSummary
    ) -> tuple[PlannerOutput, UsageStats]:
        await asyncio.sleep(0.02)
        avail = set(summary.available_modalities)
        plan = PlannerOutput(
            incident_summary=(
                f"Investigating anomaly on {summary.system} ({summary.case_id}) "
                f"around inject_time={summary.inject_time} across {len(summary.candidate_services)} services."
            ),
            available_modalities=list(summary.available_modalities),
            metrics_plan=WorkerDirective(
                modality="metrics",
                enabled="metrics" in avail,
                focus_questions=[
                    "Which services show the strongest post-injection BARO metric shifts?",
                    "Do resource metrics (cpu, mem, diskio, socket) spike directly on a candidate service?",
                ],
                priority_services=[],
                suggested_tools=["rank_anomalies", "list_metrics", "get_metric"],
            ),
            logs_plan=WorkerDirective(
                modality="logs",
                enabled=("logs" in avail or "logts" in avail),
                focus_questions=[
                    "Which log templates surge after inject_time?",
                    "Do error/timeout logs originate in a callee or upstream caller?",
                ],
                priority_services=[],
                suggested_tools=["rank_anomalies", "search_logs"],
            ),
            traces_plan=WorkerDirective(
                modality="traces",
                enabled=("traces" in avail or "tracets_lat" in avail or "tracets_err" in avail),
                focus_questions=[
                    "Which operations show latency or error rate jumps in trace_summary?",
                    "Using call_graph, which leaf or upstream service initiates the fault?",
                ],
                priority_services=[],
                suggested_tools=["call_graph", "trace_summary", "rank_anomalies"],
            ),
            uncertainties=[
                "Fixture mode active: deterministic evidence summarization, not live Gemini inference."
            ],
        )
        return plan, self._usage()

    async def select_followup_tools(
        self,
        role: WorkerRole,
        summary: BlindCaseSummary,
        directive: WorkerDirective,
        evidence_records: list[EvidenceRecord],
        reinvestigate_focus: str = "",
    ) -> tuple[list[dict[str, Any]], UsageStats]:
        await asyncio.sleep(0.01)
        cand_set = set(summary.candidate_services)
        scores = _score_services_from_records(evidence_records, cand_set)
        top_services = [
            s for s, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:2]
        ] or summary.candidate_services[:2]

        calls: list[dict[str, Any]] = []
        if role == "metrics":
            for rec in evidence_records:
                if rec.tool_name == "rank_anomalies" and rec.ok:
                    for item in rec.result.get("ranked", [])[:2]:
                        name = item.get("name")
                        if name:
                            calls.append({"tool": "get_metric", "args": {"name": name, "points": 20}})
                    break
        elif role == "logs" and "logs" in summary.available_modalities:
            for svc in top_services:
                calls.append({"tool": "search_logs", "args": {"service": svc, "limit": 10}})
        elif role == "traces" and "traces" in summary.available_modalities:
            for svc in top_services:
                calls.append({"tool": "trace_summary", "args": {"service": svc, "top_k": 10}})
        return calls, UsageStats(is_fixture=True, model_id=self.model_id)

    async def generate_worker(
        self,
        role: WorkerRole,
        summary: BlindCaseSummary,
        directive: WorkerDirective,
        evidence_records: list[EvidenceRecord],
        reinvestigate_focus: str = "",
    ) -> tuple[WorkerLLMOutput, UsageStats]:
        # Real non-blocking yield so parallel concurrency can be observed & tested
        await asyncio.sleep(0.03)
        cand_set = set(summary.candidate_services)
        ok_records = [r for r in evidence_records if r.ok]
        scores = _score_services_from_records(ok_records, cand_set)
        ranked = [
            svc for svc, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        ]
        if not ranked:
            ranked = list(summary.candidate_services[:3])
        else:
            for svc in summary.candidate_services:
                if svc not in ranked and len(ranked) < 5:
                    ranked.append(svc)
        ranked = ranked[:5]
        top_svc = ranked[0] if ranked else ""

        observations: list[EvidenceObservation] = []
        cited_ids: list[str] = []
        for rec in ok_records:
            cited_ids.append(rec.evidence_id)
            claim = _first_numeric_claim(rec, top_svc)
            services = [s for s in rec.referenced_services if s in cand_set][:3] or (
                [top_svc] if top_svc else []
            )
            observations.append(
                EvidenceObservation(
                    evidence_id=rec.evidence_id,
                    statement=f"{role} tool {rec.tool_name} highlighted {', '.join(services) or 'system'}",
                    services=services,
                    numeric_claim=claim,
                )
            )
            if len(observations) >= 4:
                break

        if not observations and evidence_records:
            first = evidence_records[0]
            cited_ids.append(first.evidence_id)
            observations.append(
                EvidenceObservation(
                    evidence_id=first.evidence_id,
                    statement=f"{role} tool {first.tool_name} completed with limited signal",
                    services=[top_svc] if top_svc else [],
                )
            )

        out = WorkerLLMOutput(
            candidate_services=ranked,
            evidence_ids=cited_ids,
            observations=observations,
            uncertainties=[
                f"Offline fixture ranking for {role}; heuristic aggregation over tool anomalies."
            ],
            confidence=0.72 if ok_records else 0.25,
            summary=f"[{role}] Top evidence-backed candidates: {', '.join(ranked[:3])}",
        )
        return out, self._usage()

    async def generate_judge(
        self,
        summary: BlindCaseSummary,
        worker_reports: list[WorkerReport],
        validation: ValidationReport,
        evidence_records: list[EvidenceRecord],
        remaining_reinvestigations: int,
    ) -> tuple[JudgeLLMOutput, UsageStats]:
        await asyncio.sleep(0.02)
        valid_reports = [
            r for r in worker_reports if r.validation_passed and r.status == "succeeded"
        ]
        if not valid_reports:
            # If workers were rejected (invalid output) and budget remains, request targeted reinvestigation
            if validation.rejected_workers and remaining_reinvestigations > 0:
                targets: list[WorkerRole] = [
                    r for r in ("metrics", "logs", "traces") if r in validation.rejected_workers
                ]  # type: ignore[assignment]
                return (
                    JudgeLLMOutput(
                        decision="reinvestigate",
                        ranked_services=[],
                        cited_evidence_ids=[],
                        reinvestigate_targets=targets,
                        reinvestigate_focus="Re-run rejected worker(s) and return strictly grounded evidence_ids.",
                        unavailable_evidence=[
                            f"{k}: {', '.join(v)}" for k, v in validation.rejected_workers.items()
                        ],
                        uncertainties=["All initial worker outputs failed validation."],
                        rationale="Requesting targeted re-investigation after validation failure.",
                        confidence=0.0,
                    ),
                    self._usage(),
                )
            return (
                JudgeLLMOutput(
                    decision="abstain",
                    ranked_services=[],
                    cited_evidence_ids=[],
                    unavailable_evidence=[
                        f"{k}: {v}" for k, v in validation.failed_workers.items()
                    ]
                    + [
                        f"{k}: {', '.join(v)}" for k, v in validation.rejected_workers.items()
                    ],
                    uncertainties=["No valid worker evidence available; abstaining honestly."],
                    rationale="Insufficient validated evidence across all modalities; refusing to guess.",
                    confidence=0.0,
                ),
                self._usage(),
            )

        # If a worker was rejected due to invalid output and reinvestigation budget remains, re-run only that worker
        if validation.rejected_workers and remaining_reinvestigations > 0:
            targets = [
                r for r in ("metrics", "logs", "traces") if r in validation.rejected_workers
            ]  # type: ignore[assignment]
            return (
                JudgeLLMOutput(
                    decision="reinvestigate",
                    ranked_services=validation.evidence_based_candidates[:5],
                    cited_evidence_ids=validation.validated_evidence_ids[:6],
                    reinvestigate_targets=targets,
                    reinvestigate_focus="Re-verify evidence IDs and numeric observations for rejected modality.",
                    unavailable_evidence=[
                        f"{k}: {', '.join(v)}" for k, v in validation.rejected_workers.items()
                    ],
                    uncertainties=["One or more worker reports failed deterministic evidence checks."],
                    rationale="Targeted re-investigation requested for rejected worker(s).",
                    confidence=0.45,
                ),
                self._usage(),
            )

        ranked = list(validation.evidence_based_candidates[:5])
        if not ranked:
            for rep in valid_reports:
                for cand in rep.candidate_services:
                    svc = normalize_candidate_to_service(cand)
                    if svc not in ranked:
                        ranked.append(svc)

        cited = list(validation.validated_evidence_ids[:8])
        degraded = bool(validation.missing_modalities)
        decision = "degraded" if degraded else "accept"
        unavailable = [
            f"{k}: {v}" for k, v in validation.failed_workers.items()
        ] + [
            f"{k} (rejected): {', '.join(v)}" for k, v in validation.rejected_workers.items()
        ]
        uncertainties = list(validation.summary_notes)
        if degraded:
            uncertainties.append(
                f"Degraded mode: operating without {', '.join(validation.missing_modalities)}."
            )

        return (
            JudgeLLMOutput(
                decision=decision,  # type: ignore[arg-type]
                ranked_services=ranked[:5],
                cited_evidence_ids=cited,
                unavailable_evidence=unavailable,
                uncertainties=uncertainties,
                rationale=(
                    f"Synthesized {len(valid_reports)}/3 validated modality reports "
                    f"(top candidates: {', '.join(ranked[:3])})."
                ),
                confidence=0.62 if degraded else 0.84,
            ),
            self._usage(),
        )

    async def generate_baseline(
        self,
        summary: BlindCaseSummary,
        evidence_records: list[EvidenceRecord],
    ) -> tuple[JudgeLLMOutput, UsageStats]:
        await asyncio.sleep(0.03)
        cand_set = set(summary.candidate_services)
        ok_records = [r for r in evidence_records if r.ok]
        scores = _score_services_from_records(ok_records, cand_set)
        ranked = [
            svc for svc, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        ][:5]
        if not ranked:
            ranked = list(summary.candidate_services[:5])
        return (
            JudgeLLMOutput(
                decision="accept" if ok_records else "abstain",
                ranked_services=ranked,
                cited_evidence_ids=[r.evidence_id for r in ok_records[:8]],
                uncertainties=["Offline fixture single-agent baseline."],
                rationale=f"Single-agent fixture synthesis across {len(ok_records)} tool records.",
                confidence=0.75 if ok_records else 0.0,
            ),
            self._usage(),
        )
