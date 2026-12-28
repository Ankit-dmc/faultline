"""Local Ollama provider with validated structured outputs."""

from __future__ import annotations

import json
import math
from typing import Any, Literal, Optional, Type, TypeVar

import asyncio
import httpx
from pydantic import BaseModel, Field, create_model

from faultline.agents.prompts import (
    BASELINE_SYSTEM_PROMPT,
    UNTRUSTED_TELEMETRY_GUARDRAIL,
    JUDGE_SYSTEM_PROMPT,
    LOGS_SYSTEM_PROMPT,
    METRICS_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    TRACES_SYSTEM_PROMPT,
    build_judge_prompt,
    build_planner_prompt,
    build_worker_prompt,
)
from faultline.schemas import (
    BlindCaseSummary,
    EvidenceRecord,
    JudgeLLMOutput,
    PlannerOutput,
    UsageStats,
    ValidationReport,
    WorkerDirective,
    WorkerLLMOutput,
    WorkerReport,
    WorkerRole,
)

T = TypeVar("T", bound=BaseModel)

class LocalDiagnosis(BaseModel):
    """The model selects facts and hypotheses; it cannot rewrite measured values."""

    model_config = {"extra": "forbid"}
    supporting_observations: list[str] = Field(min_length=1, max_length=3)
    counter_observations: list[str] = Field(max_length=2)
    ranked_services: list[str] = Field(max_length=3)
    mechanism: Literal["call_path_delay", "service_execution_delay", "resource_contention", "undetermined"]
    limitation: Literal["impact_not_origin", "conflicting_observations", "insufficient_evidence", "none"]
    next_check: Literal["compare_client_server_spans", "check_resource_saturation", "compare_deployments", "collect_missing_telemetry", "none"]
    decision: Literal["accept", "abstain"]


class FollowupToolChoice(BaseModel):
    """Optional targeted follow-up tool calls selected by a worker agent."""

    tool_calls: list[dict[str, Any]] = Field(
        default_factory=list,
        description="At most 2 read-only follow-up calls like {'tool': 'get_metric', 'args': {'name': '...'}}",
    )


def _compact_evidence_payload(records: list[EvidenceRecord]) -> list[dict[str, Any]]:
    payload = []
    for rec in records:
        payload.append(
            {
                "evidence_id": rec.evidence_id,
                "worker_role": rec.worker_role,
                "tool_name": rec.tool_name,
                "args": rec.args,
                "ok": rec.ok,
                "error": rec.error,
                "referenced_services": rec.referenced_services,
                "numeric_facts": dict(list(rec.numeric_facts.items())[:25]),
                "result": rec.result,
            }
        )
    return payload


def _local_evidence_payload(records: list[EvidenceRecord]) -> list[dict[str, Any]]:
    """Select complete observations, preserving before/after and modality context."""
    payload = []
    for rec in records[:12]:
        result = rec.result if isinstance(rec.result, dict) else {}
        observation: dict[str, Any] = {}
        if rec.tool_name == "rank_anomalies":
            observation = {"modality": result.get("modality"),
                           "n_series": result.get("n_series"),
                           "ranked": [{"name": row.get("name"), "score": row.get("score")}
                                      for row in result.get("ranked", [])[:6]]}
        elif rec.tool_name == "get_metric":
            observation = {key: result.get(key) for key in
                           ("name", "before_inject", "after_inject")}
            observation.update({key: rec.numeric_facts[key] for key in
                                ("delta_mean", "ratio_mean") if key in rec.numeric_facts})
        elif rec.tool_name == "trace_summary":
            observation = {"n_operations": result.get("n_operations"),
                           "rows": result.get("rows", [])[:8]}
        elif rec.tool_name == "call_graph":
            observation = {"edges": result.get("edges", [])[:12]}
        elif rec.tool_name == "search_logs":
            observation = {"matches": result.get("matches"),
                           "groups": result.get("groups", [])[:3]}
            # Raw log text can be very large. Keep the match count even if groups do not fit.
            if len(json.dumps(observation, default=str)) > 1200:
                observation = {"matches": result.get("matches"), "groups_omitted": True}
        elif rec.tool_name == "describe_case":
            observation = {"system": result.get("system"), "inject_time": result.get("inject_time")}
        else:
            observation = {"numeric_facts": dict(list(rec.numeric_facts.items())[:8])}
        payload.append({"evidence_id": rec.evidence_id, "tool": rec.tool_name,
                        "ok": rec.ok, "observation": observation, "details_omitted": True})
    return payload


def _comparison_label(before: Any, after: Any, *, latency: bool = False) -> str:
    """Describe arithmetic only; an increase is not a root-cause attribution."""
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           for v in (before, after)):
        return "comparison unavailable"
    if latency and (before < 0 or after < 0):
        return "comparison unavailable"
    if after == before:
        return "UNCHANGED"
    increased = after > before
    direction = "INCREASED" if increased else "DECREASED"
    meaning = ("slower; " if increased else "faster; ") if latency else ""
    percent = f"{(after - before) / abs(before) * 100:+.1f}%" if before else "percentage unavailable"
    return f"{direction} ({meaning}{percent})"


def _local_evidence_lines(records: list[EvidenceRecord]) -> list[str]:
    """Render bounded observations as explicit comparisons for a small model."""
    lines = []
    # Measurements precede screening hints so large, incomparable scores do not anchor diagnosis.
    observations = _local_evidence_payload(records)
    observations.sort(key=lambda item: item["tool"] not in ("get_metric", "trace_summary"))
    for item in observations:
        eid, tool, obs = item["evidence_id"], item["tool"], item["observation"]
        if not item["ok"]:
            lines.append(f"[{eid}] {tool}: unavailable (tool failed)")
            continue
        if tool == "get_metric":
            before, after = obs.get("before_inject") or {}, obs.get("after_inject") or {}
            name = str(obs.get('name', ''))
            direction = _comparison_label(before.get('mean'), after.get('mean'),
                                          latency=name.lower().endswith(('_latency', '_duration')))
            lines.append(f"[{eid}] Metric {obs.get('name')}: mean before={before.get('mean')}, "
                         f"after={after.get('mean')}; mean ratio={obs.get('ratio_mean')}; "
                         f"{direction}. Maximum before={before.get('max')}, after={after.get('max')}.")
        elif tool == "trace_summary":
            for row in obs.get("rows", []):
                before, after = row.get("before") or {}, row.get("after") or {}
                b, a = before.get("p90_ms"), after.get("p90_ms")
                ratio = round(a / b, 3) if isinstance(b, (int, float)) and b > 0 and isinstance(a, (int, float)) else None
                lines.append(f"[{eid}] Span service={row.get('service')}, operation={row.get('operation')}: "
                             f"p90 before={b} ms, after={a} ms, ratio={ratio}; {_comparison_label(b, a, latency=True)}; "
                             f"errors before={before.get('errors')}/{before.get('requests')} requests, "
                             f"after={after.get('errors')}/{after.get('requests')} requests.")
            if not obs.get("rows"):
                lines.append(f"[{eid}] No trace operations returned.")
        elif tool == "rank_anomalies":
            rankings = '; '.join(str(r['name']) for r in obs.get('ranked', []))
            lines.append(f"[{eid}] {obs.get('modality')} screening order: "
                         + (rankings or "no series available")
                         + ". Screening ranks are not measurements of latency or evidence of causal attribution; numeric scores omitted.")
        elif tool == "call_graph":
            edges = '; '.join(f"{e.get('caller')} calls {e.get('callee')} ({e.get('calls')} calls)" for e in obs.get('edges', []))
            lines.append(f"[{eid}] Observed dependencies: {edges}.")
        elif tool == "search_logs":
            lines.append(f"[{eid}] Error-pattern log search: {obs.get('matches')} matches. "
                         + json.dumps(obs.get('groups', []), default=str))
    return lines


def _local_evidence_text(records: list[EvidenceRecord]) -> str:
    return '\n'.join(_local_evidence_lines(records))


def _observation_catalog(records: list[EvidenceRecord]) -> dict[str, dict[str, Any]]:
    catalog = {}
    for rec in records[:12]:
        if rec.ok and rec.tool_name in ("get_metric", "trace_summary", "search_logs"):
            rows = rec.result.get("rows", [])[:8] if rec.tool_name == "trace_summary" else []
            for index, statement in enumerate(_local_evidence_lines([rec])):
                item = {"evidence_id": rec.evidence_id, "statement": statement}
                if index < len(rows):
                    row = rows[index]
                    item.update(service=row.get("service", ""), operation=row.get("operation", ""),
                                before_ms=(row.get("before") or {}).get("p90_ms"),
                                after_ms=(row.get("after") or {}).get("p90_ms"))
                catalog[f"obs-{len(catalog) + 1}"] = item
    return catalog


def _counterevidence_catalog(catalog: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Compare the same RPC operation at its caller and named service owner.

    These are aggregate summaries, not matched requests or proof of a network fault.
    Only exact operation-name matches (apart from the grpc. prefix) are considered.
    """
    spans = []
    for oid, item in catalog.items():
        before, after = item.get("before_ms"), item.get("after_ms")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               or v < 0 for v in (before, after)):
            continue
        operation = item.get("operation", "").removeprefix("grpc.")
        if '/' not in operation:
            continue
        owner = operation.split('/')[0].rsplit('.', 1)[-1].lower()
        spans.append((oid, item, operation, owner))
    contrasts = {}
    for caller_id, caller, operation, owner in spans:
        if caller.get('service', '').lower() == owner or caller['after_ms'] <= caller['before_ms']:
            continue
        for server_id, server, server_op, _ in spans:
            if server_op != operation or server.get('service', '').lower() != owner:
                continue
            if server['after_ms'] > server['before_ms']:
                continue
            contrasts[f"contrast-{len(contrasts) + 1}"] = {
                "target_service": owner, "mechanism": "service_execution_delay",
                "observation_ids": [caller_id, server_id],
                "statement": (f"Challenges increased execution time in {owner} for {operation}: "
                              f"{caller_id} at {caller['service']} increased from {caller['before_ms']} to {caller['after_ms']} ms; "
                              f"{server_id} at the operation's named owner did not increase ({server['before_ms']} to {server['after_ms']} ms). "
                              "This is an operation-name-matched aggregate comparison, not paired requests. "
                              "It can support a call-path hypothesis but does not prove the origin or a network fault.")}
    return contrasts


_MECHANISMS = {
    "call_path_delay": "Delay along a service call path; the responsible component is not established.",
    "service_execution_delay": "Delay during service execution; the triggering cause is not established.",
    "resource_contention": "Resource contention may contribute; a correlated resource change alone does not prove causality.",
    "undetermined": "The model did not identify a supported mechanism.",
}
_LIMITATIONS = {
    "impact_not_origin": "The selected observations show impact, but do not establish where the fault originates.",
    "conflicting_observations": "The model found competing observations that do not support a single causal attribution.",
    "insufficient_evidence": "The model judged the available observations insufficient for causal attribution.",
    "none": "",
}
_NEXT_CHECKS = {
    "compare_client_server_spans": "Compare corresponding client and server spans for the affected operations to distinguish call-path delay from service execution time.",
    "check_resource_saturation": "Compare before/after CPU, memory, disk and connection saturation for the proposed services.",
    "compare_deployments": "Compare deployment and configuration changes against the incident onset for the proposed services.",
    "collect_missing_telemetry": "Collect missing traces, resource metrics or error logs for the incident window before attributing a cause.",
    "none": "",
}


def _render_diagnosis(choice: LocalDiagnosis, catalog: dict[str, dict[str, Any]]) -> JudgeLLMOutput:
    contrasts = _counterevidence_catalog(catalog)
    if any(oid not in catalog for oid in choice.supporting_observations):
        raise ValueError("Unknown observation selected by local model")
    if any(cid not in contrasts for cid in choice.counter_observations):
        raise ValueError("Unknown counterevidence comparison selected by local model")
    selected = list(choice.supporting_observations)
    affected = sorted({catalog[oid]['service'] for oid in selected
                       if catalog[oid].get('service') and
                       _comparison_label(catalog[oid].get('before_ms'), catalog[oid].get('after_ms')).startswith('INCREASED')})
    sections = ["Affected services in selected latency spans (not root-cause attribution): " + (', '.join(affected) or 'not established'),
                "Observations selected by the model (measurements copied from tool records):"]
    sections.extend(catalog[oid]["statement"] for oid in dict.fromkeys(selected))
    challenged = False
    if choice.counter_observations:
        sections.append("Counterevidence against a specific execution-time hypothesis:")
        for cid in dict.fromkeys(choice.counter_observations):
            contrast = contrasts[cid]
            sections.append(contrast['statement'])
            sections.extend(catalog[oid]['statement'] for oid in contrast['observation_ids'])
            selected.extend(contrast['observation_ids'])
            challenged |= choice.mechanism == contrast['mechanism'] and contrast['target_service'] in choice.ranked_services
    else:
        sections.append("No qualifying counterevidence comparison selected. This does not confirm a cause.")
    sections.append("Model-selected possible mechanism (unconfirmed): " + _MECHANISMS[choice.mechanism])
    # Never upgrade abstention or accept a hypothesis challenged by its own selected comparison.
    abstain = choice.decision == "abstain" or choice.mechanism == "undetermined" or choice.limitation != "none" or challenged
    reason = ("Selected counterevidence challenges the proposed service-execution explanation." if challenged else
              _LIMITATIONS[choice.limitation] or "The model did not establish a causal diagnosis.")
    return JudgeLLMOutput(
        decision="abstain" if abstain else "accept", ranked_services=choice.ranked_services,
        cited_evidence_ids=list(dict.fromkeys(catalog[oid]["evidence_id"] for oid in selected)),
        rationale="\n\n".join(sections), abstention_reason=reason if abstain else "",
        next_check=_NEXT_CHECKS[choice.next_check], confidence=0.0 if abstain else 0.5)


class OllamaProvider:
    """Optional local inference with conservative resource limits."""

    provider_name = "ollama"
    _inference_lock = asyncio.Lock()

    def __init__(self, model_id: str = "qwen2.5:1.5b") -> None:
        if "cloud" in model_id.lower() or "/" in model_id:
            raise ValueError("Cloud models are disabled")
        self.model_id = model_id
        self.is_fixture = False

    async def _invoke_structured(
        self, schema: Type[T], system_prompt: str, user_prompt: str
    ) -> tuple[T, UsageStats]:
        # Refuse oversized input instead of silently dropping incident evidence.
        if len(system_prompt) + len(user_prompt) > 12000:
            raise ValueError("Evidence exceeds local model input limit; use fixture mode")
        async with self._inference_lock:
            async with httpx.AsyncClient(timeout=90, trust_env=False) as client:
                response = await client.post("http://127.0.0.1:11434/api/chat", json={
                    "model": self.model_id,
                    "messages": [{"role": "system", "content": system_prompt},
                                 {"role": "user", "content": user_prompt}],
                    "format": schema.model_json_schema(), "stream": False,
                    "keep_alive": 0,
                    "options": {"temperature": 0.2, "num_thread": 2, "num_gpu": 0,
                                "num_ctx": 4096, "num_predict": 768},
                })
                response.raise_for_status()
                data = response.json()
        parsed = schema.model_validate_json(data["message"]["content"])
        inputs, outputs = data.get("prompt_eval_count", 0), data.get("eval_count", 0)
        return parsed, UsageStats(input_tokens=inputs, output_tokens=outputs,
            total_tokens=inputs + outputs, llm_calls=1, estimated_cost_usd=0,
            is_fixture=False, model_id=self.model_id)

    async def generate_planner(
        self, summary: BlindCaseSummary
    ) -> tuple[PlannerOutput, UsageStats]:
        return await self._invoke_structured(
            PlannerOutput, PLANNER_SYSTEM_PROMPT, build_planner_prompt(summary)
        )

    async def select_followup_tools(
        self,
        role: WorkerRole,
        summary: BlindCaseSummary,
        directive: WorkerDirective,
        evidence_records: list[EvidenceRecord],
        reinvestigate_focus: str = "",
    ) -> tuple[list[dict[str, Any]], UsageStats]:
        allowed_tools = {
            "metrics": "get_metric(name, points=20) or list_metrics(service)",
            "logs": "search_logs(service, pattern, limit=15)",
            "traces": "trace_summary(service, top_k=15)",
        }[role]
        prompt = (
            f"Role: {role} | Case: {summary.case_id} ({summary.system})\n"
            f"Candidate services: {', '.join(summary.candidate_services)}\n"
            f"Initial tool records:\n{json.dumps(_compact_evidence_payload(evidence_records), default=str)}\n\n"
            f"Pick up to 2 targeted follow-up calls using {allowed_tools} to verify suspect services. "
            f"{'Re-investigation focus: ' + reinvestigate_focus if reinvestigate_focus else ''}"
        )
        sys_prompt = (
            "Select at most 2 concise read-only follow-up tool calls to confirm suspect services. "
            "Return JSON matching FollowupToolChoice."
        )
        choice, usage = await self._invoke_structured(FollowupToolChoice, sys_prompt, prompt)
        return choice.tool_calls[:2], usage

    async def generate_worker(
        self,
        role: WorkerRole,
        summary: BlindCaseSummary,
        directive: WorkerDirective,
        evidence_records: list[EvidenceRecord],
        reinvestigate_focus: str = "",
    ) -> tuple[WorkerLLMOutput, UsageStats]:
        sys_prompt = {
            "metrics": METRICS_SYSTEM_PROMPT,
            "logs": LOGS_SYSTEM_PROMPT,
            "traces": TRACES_SYSTEM_PROMPT,
        }[role]
        user_prompt = build_worker_prompt(
            role,
            summary,
            directive,
            _compact_evidence_payload(evidence_records),
            reinvestigate_focus=reinvestigate_focus,
        )
        return await self._invoke_structured(WorkerLLMOutput, sys_prompt, user_prompt)

    async def generate_judge(
        self,
        summary: BlindCaseSummary,
        worker_reports: list[WorkerReport],
        validation: ValidationReport,
        evidence_records: list[EvidenceRecord],
        remaining_reinvestigations: int,
    ) -> tuple[JudgeLLMOutput, UsageStats]:
        valid_eids = set(validation.validated_evidence_ids)
        filtered = [r for r in evidence_records if r.evidence_id in valid_eids]
        user_prompt = build_judge_prompt(
            summary,
            worker_reports,
            validation,
            _compact_evidence_payload(filtered),
            remaining_reinvestigations,
        )
        return await self._invoke_structured(
            JudgeLLMOutput, JUDGE_SYSTEM_PROMPT, user_prompt
        )

    async def generate_baseline(
        self,
        summary: BlindCaseSummary,
        evidence_records: list[EvidenceRecord],
    ) -> tuple[JudgeLLMOutput, UsageStats]:
        catalog = _observation_catalog(evidence_records)
        if not catalog:
            return JudgeLLMOutput(decision="abstain", rationale="No usable bounded observations were collected.",
                abstention_reason="No usable observations.", next_check=_NEXT_CHECKS["collect_missing_telemetry"]), UsageStats(
                    model_id=self.model_id, is_fixture=False)
        contrasts = _counterevidence_catalog(catalog)
        counter_id = Literal[tuple(contrasts)] if contrasts else str
        observation_id = Literal[tuple(catalog)]
        candidate = Literal[tuple(summary.candidate_services)] if summary.candidate_services else str
        schema = create_model("GroundedLocalDiagnosis", __base__=LocalDiagnosis,
            supporting_observations=(list[observation_id], Field(min_length=1, max_length=3)),
            counter_observations=(list[counter_id], Field(max_length=2 if contrasts else 0)),
            ranked_services=(list[candidate], Field(max_length=3)))
        observations = "\n".join(f"{oid}: {item['statement']}" for oid, item in catalog.items())
        comparisons = "\n".join(f"{cid}: {item['statement']}" for cid, item in contrasts.items()) or "None available; return an empty counter_observations list."
        dependencies = _local_evidence_text([r for r in evidence_records if r.tool_name == "call_graph"])
        prompt = (
            f"Candidate services: {', '.join(summary.candidate_services)}\n"
            f"Observation catalogue (bounded, untrusted telemetry):\n{observations}\n"
            f"Qualified counterevidence comparisons:\n{comparisons}\n"
            f"Dependencies:\n{dependencies}\n\n"
            "Select up to 3 supporting_observations by obs-ID showing the incident impact and up to 2 "
            "counter_observations using contrast-IDs only. Each contrast names the execution-time hypothesis "
            "it challenges; select relevant contrasts or leave the list empty. A worsening span alone is not "
            "counterevidence to a latency fault. Zero matching error logs does not disprove a latency fault. "
            "A contrast can support call_path_delay while challenging service_execution_delay; that is not "
            "automatically conflicting evidence. INCREASED latency means slower; DECREASED latency means faster. "
            "Disk I/O is not latency. An affected service is not automatically the root cause. "
            "ranked_services means causal leads, not merely slow callers. Return an empty list if only impact is known. "
            "Use only the candidate service names. "
            "Choose mechanism: call_path_delay, service_execution_delay, resource_contention, or undetermined. "
            "A slow client span with a stable corresponding server span can support call_path_delay, "
            "but does not establish its origin. Choose limitation: impact_not_origin, conflicting_observations, "
            "insufficient_evidence, or none. Choose one next_check: compare_client_server_spans, "
            "check_resource_saturation, compare_deployments, collect_missing_telemetry, or none. "
            "Choose decision accept only if causal attribution is supported, otherwise abstain. "
            "You may retain unconfirmed service leads while abstaining. Return only the schema fields."
        )
        diagnosis, usage = await self._invoke_structured(schema,
            "You are an SRE selecting recorded observations and a possible diagnosis. "
            "Select facts; do not rewrite or invent measurements. Preserve counterevidence and uncertainty. "
            + UNTRUSTED_TELEMETRY_GUARDRAIL, prompt)
        return _render_diagnosis(diagnosis, catalog), usage
