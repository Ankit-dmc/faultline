"""Runtime failure injection hooks and per-run execution registry."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, Optional

from faultline.config import Settings
from faultline.providers.base import LLMProvider
from faultline.schemas import (
    FailureInjectionConfig,
    NodeStatus,
    RunEvent,
    WorkerLLMOutput,
    utc_now_iso,
)


class TransientWorkerError(ConnectionError):
    """Recoverable runtime exception injected on early attempts."""


class PermanentWorkerError(RuntimeError):
    """Unrecoverable exception raised across all retry attempts."""


class RunInterruptedError(RuntimeError):
    """Simulated crash/interruption halting execution mid-flight for checkpoint resume."""


EventCallback = Callable[[RunEvent], Awaitable[None]]


@dataclass
class RunRuntime:
    """Ephemeral per-execution runtime handles (kept outside serializable GraphState)."""

    run_id: str
    thread_id: str
    execution_pass: int
    case_dir: Path
    provider: LLMProvider
    settings: Settings
    failure_config: FailureInjectionConfig
    started_monotonic: float
    event_callback: Optional[EventCallback] = None
    attempts: dict[tuple[str, int], int] = field(default_factory=dict)
    total_tool_calls: int = 0
    total_llm_calls: int = 0
    event_seq: int = 0
    emitted_events: list[RunEvent] = field(default_factory=list)
    executed_nodes_this_pass: list[str] = field(default_factory=list)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def next_attempt(self, node_name: str, round_num: int) -> int:
        async with self._lock:
            key = (node_name, round_num)
            nxt = self.attempts.get(key, 0) + 1
            self.attempts[key] = nxt
            return nxt

    async def current_attempt(self, node_name: str, round_num: int) -> int:
        async with self._lock:
            return self.attempts.get((node_name, round_num), 1)

    async def record_tool_calls(self, count: int) -> None:
        async with self._lock:
            if self.total_tool_calls + count > self.settings.max_tool_calls_per_run:
                raise RuntimeError(
                    f"Run tool-call budget exceeded ({self.settings.max_tool_calls_per_run})"
                )
            self.total_tool_calls += count

    async def record_llm_call(self, count: int = 1) -> None:
        async with self._lock:
            if self.total_llm_calls + count > self.settings.max_llm_calls_per_run:
                raise RuntimeError(
                    f"Run LLM-call budget exceeded ({self.settings.max_llm_calls_per_run})"
                )
            self.total_llm_calls += count

    async def note_executed(self, node_name: str) -> None:
        async with self._lock:
            if node_name not in self.executed_nodes_this_pass:
                self.executed_nodes_this_pass.append(node_name)

    async def emit(
        self,
        *,
        node: str,
        event_type: str,
        message: str,
        attempt: int = 1,
        round_num: int = 1,
        status: Optional[NodeStatus] = None,
        details: dict | None = None,
    ) -> RunEvent:
        import time

        async with self._lock:
            self.event_seq += 1
            seq = self.event_seq
            elapsed_ms = round((time.monotonic() - self.started_monotonic) * 1000, 2)
            ev = RunEvent(
                seq=seq,
                run_id=self.run_id,
                thread_id=self.thread_id,
                timestamp=utc_now_iso(),
                monotonic_ms=elapsed_ms,
                node=node,
                event_type=event_type,
                attempt=attempt,
                round_num=round_num,
                status=status,
                message=message,
                details=details or {},
            )
            self.emitted_events.append(ev)
        if self.event_callback is not None:
            await self.event_callback(ev)
        return ev


_RUNTIME_REGISTRY: dict[str, RunRuntime] = {}


def register_runtime(runtime: RunRuntime) -> None:
    _RUNTIME_REGISTRY[runtime.run_id] = runtime


def get_runtime(run_id: str) -> RunRuntime:
    rt = _RUNTIME_REGISTRY.get(run_id)
    if rt is None:
        raise RuntimeError(f"RunRuntime not registered for run_id={run_id!r}")
    return rt


def unregister_runtime(run_id: str) -> None:
    _RUNTIME_REGISTRY.pop(run_id, None)


def canonical_node_target(node_name: str) -> str:
    """Map worker graph node names like 'metrics_worker' to target keys like 'metrics'."""
    if node_name.endswith("_worker"):
        return node_name[: -len("_worker")]
    return node_name


async def maybe_inject_pre_execution_fault(
    runtime: RunRuntime, node_name: str, round_num: int, attempt: int
) -> None:
    """Inject real runtime faults (transient, timeout, permanent, interruption) at boundary."""
    cfg = runtime.failure_config
    target = canonical_node_target(node_name)
    if cfg.mode == "none" or cfg.target_node != target:
        return

    if cfg.mode == "transient_error":
        fail_n = cfg.fail_attempts if cfg.fail_attempts is not None else 1
        if round_num == 1 and attempt <= fail_n:
            raise TransientWorkerError(
                f"Injected transient error on {target} (round={round_num}, attempt={attempt})"
            )

    elif cfg.mode == "permanent_failure":
        raise PermanentWorkerError(
            f"Injected permanent failure on {target} (round={round_num}, attempt={attempt})"
        )

    elif cfg.mode == "timeout":
        # Exceeds LangGraph TimeoutPolicy deadline so real asyncio cancellation occurs.
        # On round > 1 (targeted reinvestigation), only timeout again if fail_attempts requires it.
        fail_n = cfg.fail_attempts if cfg.fail_attempts is not None else cfg.max_attempts + 1
        if round_num == 1 and attempt <= fail_n:
            await asyncio.sleep(cfg.timeout_delay_s)

    elif cfg.mode == "interruption":
        # Allow sibling workers enough time to finish and commit to SQLite before simulating crash.
        delay = max(0.08, cfg.timeout_delay_s if cfg.timeout_delay_s > 0.4 else 0.9)
        await asyncio.sleep(delay)
        raise RunInterruptedError(
            f"Simulated interruption on {target} (execution_pass={runtime.execution_pass})"
        )


def maybe_inject_invalid_output(
    runtime: RunRuntime,
    node_name: str,
    round_num: int,
    attempt: int,
    output: WorkerLLMOutput,
) -> WorkerLLMOutput:
    """Inject malformed schema, nonexistent evidence_id, or altered numeric observation."""
    cfg = runtime.failure_config
    target = canonical_node_target(node_name)
    if cfg.mode != "invalid_output" or cfg.target_node != target:
        return output

    # By default inject only on round 1 so targeted reinvestigation in round 2 can recover
    # unless fail_attempts >= 2 explicitly keeps invalid output on round 2.
    max_bad_rounds = 2 if (cfg.fail_attempts and cfg.fail_attempts >= 2) else 1
    if round_num > max_bad_rounds:
        return output

    variant = cfg.invalid_variant
    if variant == "nonexistent_evidence_id":
        mutated = output.model_copy(deep=True)
        fake_id = f"ev-fabricated-{target}-9999"
        mutated.evidence_ids = [fake_id] + list(mutated.evidence_ids)
        if mutated.observations:
            mutated.observations[0].evidence_id = fake_id
        return mutated

    if variant == "altered_numeric":
        mutated = output.model_copy(deep=True)
        for obs in mutated.observations:
            if obs.numeric_claim is not None:
                obs.numeric_claim.claimed_value = round(
                    obs.numeric_claim.claimed_value * 37.5 + 999.123, 4
                )
                return mutated
        # If no numeric claim existed yet, fabricate a mismatched one on first cited id
        if mutated.observations and mutated.evidence_ids:
            from faultline.schemas import NumericClaim

            mutated.observations[0].numeric_claim = NumericClaim(
                evidence_id=mutated.evidence_ids[0],
                fact_key="nonexistent_or_tampered_metric",
                claimed_value=99999.9,
                service=mutated.candidate_services[0] if mutated.candidate_services else "",
            )
        return mutated

    if variant == "malformed_schema":
        # Empty candidate_services + unknown service reference triggers deterministic rejection
        return WorkerLLMOutput(
            candidate_services=["nonexistent_ghost_service"],
            evidence_ids=[],
            observations=[],
            uncertainties=["Malformed schema injected"],
            confidence=0.99,
            summary="Injected invalid worker schema output",
        )

    return output
