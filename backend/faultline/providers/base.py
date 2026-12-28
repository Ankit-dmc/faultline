"""Base protocol for FaultLine LLM providers."""

from __future__ import annotations

from typing import Any, Protocol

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


class LLMProvider(Protocol):
    """Unified async interface implemented by OllamaProvider and FixtureProvider."""

    provider_name: str
    model_id: str
    is_fixture: bool

    async def generate_planner(
        self, summary: BlindCaseSummary
    ) -> tuple[PlannerOutput, UsageStats]: ...

    async def select_followup_tools(
        self,
        role: WorkerRole,
        summary: BlindCaseSummary,
        directive: WorkerDirective,
        evidence_records: list[EvidenceRecord],
        reinvestigate_focus: str = "",
    ) -> tuple[list[dict[str, Any]], UsageStats]: ...

    async def generate_worker(
        self,
        role: WorkerRole,
        summary: BlindCaseSummary,
        directive: WorkerDirective,
        evidence_records: list[EvidenceRecord],
        reinvestigate_focus: str = "",
    ) -> tuple[WorkerLLMOutput, UsageStats]: ...

    async def generate_judge(
        self,
        summary: BlindCaseSummary,
        worker_reports: list[WorkerReport],
        validation: ValidationReport,
        evidence_records: list[EvidenceRecord],
        remaining_reinvestigations: int,
    ) -> tuple[JudgeLLMOutput, UsageStats]: ...

    async def generate_baseline(
        self,
        summary: BlindCaseSummary,
        evidence_records: list[EvidenceRecord],
    ) -> tuple[JudgeLLMOutput, UsageStats]: ...
