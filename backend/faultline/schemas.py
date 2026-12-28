"""Strict Pydantic schemas for FaultLine's agents, evidence, failures, events, and evaluation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

AgentRole = Literal["planner", "metrics", "logs", "traces", "judge", "baseline"]
WorkerRole = Literal["metrics", "logs", "traces"]
NodeTarget = Literal["planner", "metrics", "logs", "traces", "judge"]
NodeStatus = Literal[
    "queued",
    "running",
    "retrying",
    "succeeded",
    "failed",
    "degraded",
    "interrupted",
    "abstained",
    "rejected",
]
FailureMode = Literal[
    "none",
    "transient_error",
    "timeout",
    "permanent_failure",
    "invalid_output",
    "interruption",
]
InvalidOutputVariant = Literal[
    "malformed_schema",
    "nonexistent_evidence_id",
    "altered_numeric",
]
JudgeDecisionType = Literal["accept", "reinvestigate", "degraded", "abstain", "failed"]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


class UsageStats(BaseModel):
    """LLM and tool resource consumption accounting."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    estimated_cost_usd: Optional[float] = None
    is_fixture: bool = False
    model_id: str = ""

    def add(self, other: "UsageStats") -> "UsageStats":
        cost: Optional[float] = None
        if self.estimated_cost_usd is not None or other.estimated_cost_usd is not None:
            cost = round(
                (self.estimated_cost_usd or 0.0) + (other.estimated_cost_usd or 0.0), 6
            )
        return UsageStats(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            llm_calls=self.llm_calls + other.llm_calls,
            tool_calls=self.tool_calls + other.tool_calls,
            estimated_cost_usd=cost,
            is_fixture=self.is_fixture or other.is_fixture,
            model_id=other.model_id or self.model_id,
        )


class FailureInjectionConfig(BaseModel):
    """Runtime failure injection configuration applied at node/tool boundaries."""

    target_node: Optional[NodeTarget] = None
    mode: FailureMode = "none"
    invalid_variant: InvalidOutputVariant = "nonexistent_evidence_id"
    timeout_delay_s: float = Field(default=0.4, ge=0.01, le=60.0)
    worker_timeout_s: Optional[float] = Field(default=None, ge=0.01, le=120.0)
    recovery_enabled: bool = True
    max_attempts: int = Field(default=3, ge=1, le=5)
    fail_attempts: Optional[int] = Field(default=None, ge=1, le=10)
    clear_on_resume: bool = True

    @model_validator(mode="after")
    def validate_target(self) -> "FailureInjectionConfig":
        if self.mode != "none" and self.target_node is None:
            raise ValueError("target_node must be set when failure mode is not 'none'")
        return self


class BlindCaseSummary(BaseModel):
    """Sanitized case metadata visible to runtime agents (zero answer leakage)."""

    case_id: str
    dataset: str
    system: str
    inject_time: int
    window_start: int
    window_end: int
    available_modalities: list[str]
    candidate_services: list[str]
    n_candidate_metrics: int


class EvidenceRecord(BaseModel):
    """Immutable record of one sanitized read-only tool invocation."""

    evidence_id: str
    worker_role: str
    round_num: int
    attempt: int
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    error: Optional[str] = None
    duration_ms: int = 0
    result: dict[str, Any] = Field(default_factory=dict)
    numeric_facts: dict[str, float] = Field(default_factory=dict)
    referenced_services: list[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=utc_now_iso)


class WorkerDirective(BaseModel):
    """Investigation plan directive emitted by Planner for one specialist worker."""

    modality: WorkerRole
    enabled: bool = True
    focus_questions: list[str] = Field(min_length=1, max_length=6)
    priority_services: list[str] = Field(default_factory=list)
    suggested_tools: list[str] = Field(min_length=1, max_length=6)


class PlannerOutput(BaseModel):
    """Structured plan returned by the Planner role (never diagnoses prematurely)."""

    incident_summary: str
    available_modalities: list[str]
    metrics_plan: WorkerDirective
    logs_plan: WorkerDirective
    traces_plan: WorkerDirective
    uncertainties: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_modalities(self) -> "PlannerOutput":
        if self.metrics_plan.modality != "metrics":
            raise ValueError("metrics_plan.modality must be 'metrics'")
        if self.logs_plan.modality != "logs":
            raise ValueError("logs_plan.modality must be 'logs'")
        if self.traces_plan.modality != "traces":
            raise ValueError("traces_plan.modality must be 'traces'")
        return self


class PlannerRecord(BaseModel):
    """Persisted Planner execution outcome."""

    status: NodeStatus
    attempt: int = 1
    started_at: str
    finished_at: str
    duration_ms: int
    plan: Optional[PlannerOutput] = None
    error_details: Optional[str] = None
    validation_errors: list[str] = Field(default_factory=list)
    usage: UsageStats = Field(default_factory=UsageStats)


class NumericClaim(BaseModel):
    """A directly verifiable numeric observation linked to a specific EvidenceRecord."""

    evidence_id: str
    fact_key: str
    claimed_value: float
    service: str = ""


class EvidenceObservation(BaseModel):
    """A cited observation produced by a worker."""

    evidence_id: str
    statement: str
    services: list[str] = Field(default_factory=list)
    numeric_claim: Optional[NumericClaim] = None


class WorkerLLMOutput(BaseModel):
    """Structured LLM hypothesis returned by a specialist worker."""

    candidate_services: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    observations: list[EvidenceObservation] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    summary: str = ""


class WorkerReport(BaseModel):
    """Complete typed worker output stored in graph state after validation."""

    role: WorkerRole
    round_num: int = 1
    status: NodeStatus
    attempt: int = 1
    started_at: str
    finished_at: str
    duration_ms: int
    candidate_services: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    observations: list[EvidenceObservation] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    error_details: Optional[str] = None
    validation_errors: list[str] = Field(default_factory=list)
    validation_passed: bool = True
    summary: str = ""
    usage: UsageStats = Field(default_factory=UsageStats)


class NumericCheckResult(BaseModel):
    """Deterministic verification outcome for a claimed numeric tool output."""

    worker_role: WorkerRole
    evidence_id: str
    fact_key: str
    claimed_value: float
    actual_value: Optional[float] = None
    passed: bool
    reason: str


class ValidationReport(BaseModel):
    """Deterministic aggregation and verification report prior to Judge synthesis."""

    round_num: int
    valid_workers: list[WorkerRole] = Field(default_factory=list)
    rejected_workers: dict[str, list[str]] = Field(default_factory=dict)
    failed_workers: dict[str, str] = Field(default_factory=dict)
    missing_modalities: list[str] = Field(default_factory=list)
    validated_evidence_ids: list[str] = Field(default_factory=list)
    numeric_checks: list[NumericCheckResult] = Field(default_factory=list)
    candidate_vocabulary_ok: bool = True
    evidence_based_candidates: list[str] = Field(default_factory=list)
    conflicting_hypotheses: bool = False
    summary_notes: list[str] = Field(default_factory=list)


class JudgeLLMOutput(BaseModel):
    """Structured decision from the Judge role."""

    decision: Literal["accept", "reinvestigate", "degraded", "abstain"]
    ranked_services: list[str] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)
    reinvestigate_targets: list[WorkerRole] = Field(default_factory=list)
    reinvestigate_focus: str = ""
    unavailable_evidence: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    abstention_reason: str = ""
    next_check: str = ""
    rationale: str = ""
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class JudgeVerdict(BaseModel):
    """Audited final or intermediate Judge verdict after deterministic grounding checks."""

    decision: JudgeDecisionType
    round_num: int = 1
    attempt: int = 1
    ranked_services: list[str] = Field(default_factory=list)
    provisional_services: list[str] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)
    verified_evidence_ids: list[str] = Field(default_factory=list)
    unverified_claims: list[str] = Field(default_factory=list)
    unavailable_evidence: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    reinvestigate_targets: list[WorkerRole] = Field(default_factory=list)
    reinvestigate_focus: str = ""
    abstention_reason: str = ""
    next_check: str = ""
    rationale: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    is_degraded: bool = False
    is_abstained: bool = False
    error_details: Optional[str] = None
    usage: UsageStats = Field(default_factory=UsageStats)


class RunEvent(BaseModel):
    """Real-time observability event emitted by graph execution."""

    seq: int
    run_id: str
    thread_id: str
    timestamp: str = Field(default_factory=utc_now_iso)
    monotonic_ms: float = 0.0
    node: str
    event_type: str
    attempt: int = 1
    round_num: int = 1
    status: Optional[NodeStatus] = None
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class InvestigationRequest(BaseModel):
    """API request payload to launch a FaultLine investigation run."""

    case_id: str
    provider: Optional[Literal["fixture", "ollama"]] = None
    model_id: Optional[str] = None
    architecture: Literal["multi_agent", "single_agent"] = "multi_agent"
    failure_injection: FailureInjectionConfig = Field(
        default_factory=FailureInjectionConfig
    )
    thread_id: Optional[str] = None
    interrupt_before: list[str] = Field(default_factory=list)
    max_reinvestigations: int = Field(default=1, ge=0, le=2)


class RunSummary(BaseModel):
    """Full persisted investigation run record returned by the API."""

    run_id: str
    thread_id: str
    case_id: str
    system: str
    architecture: Literal["multi_agent", "single_agent"]
    provider: str
    model_id: str
    is_fixture: bool
    status: NodeStatus
    failure_injection: FailureInjectionConfig
    started_at: str
    finished_at: Optional[str] = None
    wall_time_ms: int = 0
    executed_nodes: list[str] = Field(default_factory=list)
    reused_nodes: list[str] = Field(default_factory=list)
    node_statuses: dict[str, NodeStatus] = Field(default_factory=dict)
    planner: Optional[PlannerRecord] = None
    worker_reports: list[WorkerReport] = Field(default_factory=list)
    validation: Optional[ValidationReport] = None
    verdict: Optional[JudgeVerdict] = None
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    events: list[RunEvent] = Field(default_factory=list)
    usage: UsageStats = Field(default_factory=UsageStats)
    checkpoint_available: bool = False
    error_details: Optional[str] = None
