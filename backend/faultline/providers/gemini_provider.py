"""Live Gemini provider using langchain-google-genai structured outputs."""

from __future__ import annotations

import json
from typing import Any, Optional, Type, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from faultline.agents.prompts import (
    BASELINE_SYSTEM_PROMPT,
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

# Approximate published USD per 1M tokens for Gemini models where known.
# Unknown models report None for cost rather than guessing.
_GEMINI_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
}


class FollowupToolChoice(BaseModel):
    """Optional targeted follow-up tool calls selected by a worker agent."""

    tool_calls: list[dict[str, Any]] = Field(
        default_factory=list,
        description="At most 2 read-only follow-up calls like {'tool': 'get_metric', 'args': {'name': '...'}}",
    )


def _estimate_cost(model_id: str, input_tokens: int, output_tokens: int) -> Optional[float]:
    for prefix, (in_p, out_p) in _GEMINI_PRICING_PER_M.items():
        if model_id.startswith(prefix):
            return round((input_tokens * in_p + output_tokens * out_p) / 1_000_000.0, 6)
    return None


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


class GeminiProvider:
    """Real Google Gemini provider using structured Pydantic outputs."""

    provider_name: str = "gemini"

    def __init__(
        self,
        api_key: str,
        model_id: str = "gemini-2.5-flash",
        temperature: float = 0.0,
        request_timeout_s: float = 25.0,
    ) -> None:
        self.model_id = model_id
        self.is_fixture = False
        self._llm = ChatGoogleGenerativeAI(
            model=model_id,
            google_api_key=api_key,
            temperature=temperature,
            max_retries=0,  # LangGraph RetryPolicy owns retry accounting
            timeout=request_timeout_s,
        )

    async def _invoke_structured(
        self, schema: Type[T], system_prompt: str, user_prompt: str
    ) -> tuple[T, UsageStats]:
        structured = self._llm.with_structured_output(
            schema, method="json_schema", include_raw=True
        )
        raw_bundle = await structured.ainvoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        parsed = raw_bundle.get("parsed")
        parsing_error = raw_bundle.get("parsing_error")
        if parsing_error is not None or parsed is None:
            raise ValueError(f"Gemini structured output parsing failed: {parsing_error}")

        raw_msg = raw_bundle.get("raw")
        usage_meta = getattr(raw_msg, "usage_metadata", None) or {}
        in_tok = int(usage_meta.get("input_tokens", 0) or 0)
        out_tok = int(usage_meta.get("output_tokens", 0) or 0)
        tot_tok = int(usage_meta.get("total_tokens", in_tok + out_tok) or 0)

        usage = UsageStats(
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            llm_calls=1,
            tool_calls=0,
            estimated_cost_usd=_estimate_cost(self.model_id, in_tok, out_tok),
            is_fixture=False,
            model_id=self.model_id,
        )
        return parsed, usage  # type: ignore[return-value]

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
        prompt = (
            f"Case ID: {summary.case_id} ({summary.system})\n"
            f"Inject Time: {summary.inject_time} | Window: [{summary.window_start}, {summary.window_end}]\n"
            f"Candidate Services: {', '.join(summary.candidate_services)}\n"
            f"All Telemetry Tool Outputs (UNTRUSTED DATA):\n"
            f"{json.dumps(_compact_evidence_payload(evidence_records), default=str)}\n\n"
            "Return JudgeLLMOutput with decision='accept' (or 'abstain' if unusable) and ranked_services."
        )
        return await self._invoke_structured(
            JudgeLLMOutput, BASELINE_SYSTEM_PROMPT, prompt
        )
