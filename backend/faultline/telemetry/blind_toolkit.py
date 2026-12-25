"""Blind, isolated read-only wrapper around RCAEval's CaseToolkit."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from RCAEval.agent.toolkit import CaseToolkit
from RCAEval.benchmark.scoring import to_service

from faultline.schemas import BlindCaseSummary, EvidenceRecord, utc_now_iso

_FORBIDDEN_LEAK_PATTERNS = [
    re.compile(r"\.answers\.jsonl", re.I),
    re.compile(r"root_cause", re.I),
    re.compile(r"re2[-_]?ob_", re.I),
    re.compile(r"_(?:cpu|mem|disk|socket|delay|loss)[/_]\d+", re.I),
]


def assert_blind_case_dir(case_dir: Path) -> dict[str, Any]:
    """Verify that a case directory is a valid blind export with zero answer leaks."""
    resolved = case_dir.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Blind case directory not found: {resolved}")

    # Never allow symlinks inside blind case dirs (symlinks can leak raw source path)
    for entry in resolved.iterdir():
        if entry.is_symlink():
            raise PermissionError(
                f"Refusing symlink inside blind case dir (answer-leak risk): {entry.name}"
            )
        if "answer" in entry.name.lower() or "ground_truth" in entry.name.lower():
            raise PermissionError(
                f"Refusing answer-bearing file inside blind case dir: {entry.name}"
            )

    task_path = resolved / "task.json"
    if not task_path.is_file():
        raise FileNotFoundError(f"Missing task.json in blind case dir: {resolved}")

    task = json.loads(task_path.read_text(encoding="utf-8"))
    case_id = str(task.get("case_id", ""))
    if not case_id or any(p.search(case_id) for p in _FORBIDDEN_LEAK_PATTERNS):
        raise ValueError(f"Suspicious non-blind case_id detected: {case_id!r}")
    return task


def _sanitize_text(text: str) -> str:
    """Redact accidental path-like strings or prompt-injection control markers."""
    cleaned = re.sub(r"/[^\s\"']+/data/[^\s\"']+", "<redacted-path>", text)
    return cleaned


def _sanitize_value(val: Any) -> Any:
    if isinstance(val, str):
        return _sanitize_text(val)
    if isinstance(val, list):
        return [_sanitize_value(v) for v in val]
    if isinstance(val, dict):
        return {k: _sanitize_value(v) for k, v in val.items()}
    return val


def _extract_numeric_facts(
    tool_name: str, result: dict[str, Any], candidate_services: set[str]
) -> tuple[dict[str, float], list[str]]:
    """Deterministically extract directly checkable numeric facts and services."""
    facts: dict[str, float] = {}
    services: set[str] = set()

    if "error" in result:
        return facts, []

    if tool_name == "describe_case":
        facts["n_candidate_metrics"] = float(result.get("n_candidate_metrics", 0))
        facts["n_candidate_services"] = float(
            len(result.get("candidate_services", []))
        )
        return facts, sorted(
            s for s in result.get("candidate_services", []) if s in candidate_services
        )

    if tool_name == "rank_anomalies":
        ranked = result.get("ranked", [])
        facts["n_series"] = float(result.get("n_series", len(ranked)))
        for idx, item in enumerate(ranked[:20], start=1):
            name = str(item.get("name", ""))
            score = item.get("score")
            if isinstance(score, (int, float)):
                facts[f"ranked.{name}.score"] = float(score)
                facts[f"rank_{idx}_score"] = float(score)
            svc = to_service(name.lower())
            if svc in candidate_services:
                services.add(svc)
        return facts, sorted(services)

    if tool_name == "get_metric":
        metric_name = str(result.get("name", ""))
        svc = to_service(metric_name.lower())
        if svc in candidate_services:
            services.add(svc)
        before = result.get("before_inject") or {}
        after = result.get("after_inject") or {}
        for side_name, side in (("before", before), ("after", after)):
            for stat in ("mean", "max"):
                v = side.get(stat)
                if isinstance(v, (int, float)):
                    facts[f"metric.{metric_name}.{side_name}_{stat}"] = float(v)
                    facts[f"{side_name}_{stat}"] = float(v)
        b_mean = before.get("mean")
        a_mean = after.get("mean")
        if isinstance(b_mean, (int, float)) and isinstance(a_mean, (int, float)):
            facts["delta_mean"] = round(float(a_mean) - float(b_mean), 4)
            if abs(float(b_mean)) > 1e-9:
                facts["ratio_mean"] = round(float(a_mean) / float(b_mean), 4)
        return facts, sorted(services)

    if tool_name == "search_logs":
        facts["matches"] = float(result.get("matches", 0))
        facts["n_groups"] = float(result.get("n_groups", 0))
        for idx, grp in enumerate(result.get("groups", [])[:20], start=1):
            svc = str(grp.get("service", "")).lower()
            if svc in candidate_services:
                services.add(svc)
            before_n = grp.get("before", 0)
            after_n = grp.get("after", 0)
            if isinstance(before_n, (int, float)) and isinstance(after_n, (int, float)):
                facts[f"group.{idx}.{svc}.before"] = float(before_n)
                facts[f"group.{idx}.{svc}.after"] = float(after_n)
                facts[f"group.{idx}.{svc}.delta"] = float(after_n - before_n)
        return facts, sorted(services)

    if tool_name == "trace_summary":
        facts["n_operations"] = float(result.get("n_operations", 0))
        for idx, row in enumerate(result.get("rows", [])[:20], start=1):
            svc = str(row.get("service", "")).lower()
            op = str(row.get("operation", ""))
            if svc in candidate_services:
                services.add(svc)
            chg = row.get("change")
            if isinstance(chg, (int, float)):
                facts[f"op.{svc}.{op}.change"] = float(chg)
                facts[f"row_{idx}_change"] = float(chg)
            for side_name in ("before", "after"):
                side = row.get(side_name) or {}
                for k in ("requests", "p50_ms", "p90_ms", "errors"):
                    v = side.get(k)
                    if isinstance(v, (int, float)):
                        facts[f"op.{svc}.{op}.{side_name}_{k}"] = float(v)
        return facts, sorted(services)

    if tool_name == "call_graph":
        edges = result.get("edges", [])
        facts["n_edges"] = float(len(edges))
        for edge in edges[:30]:
            caller = str(edge.get("caller", "")).lower()
            callee = str(edge.get("callee", "")).lower()
            calls = edge.get("calls")
            if caller in candidate_services:
                services.add(caller)
            if callee in candidate_services:
                services.add(callee)
            if isinstance(calls, (int, float)):
                facts[f"edge.{caller}->{callee}.calls"] = float(calls)
        return facts, sorted(services)

    return facts, sorted(services)


class BlindCaseToolkit:
    """Per-worker isolated read-only observation toolkit over one blind RCAEval case."""

    # Submit is excluded from worker observation tools; workers return structured schemas.
    READ_ONLY_TOOLS = frozenset(
        {
            "describe_case",
            "list_metrics",
            "get_metric",
            "rank_anomalies",
            "search_logs",
            "trace_summary",
            "call_graph",
        }
    )

    def __init__(
        self,
        case_dir: Path,
        worker_role: str,
        round_num: int = 1,
        attempt: int = 1,
        max_calls: int = 12,
    ) -> None:
        self.case_dir = Path(case_dir)
        self.task = assert_blind_case_dir(self.case_dir)
        self.worker_role = worker_role
        self.round_num = round_num
        self.attempt = attempt
        self.max_calls = max_calls
        self._tk = CaseToolkit(str(self.case_dir))
        self._candidate_services = set(self.task.get("candidate_services", []))
        self._seq = 0
        self.records: list[EvidenceRecord] = []

    def summary(self) -> BlindCaseSummary:
        """Return sanitized case context safe for any agent prompt."""
        desc = self._tk.describe_case()
        return BlindCaseSummary(
            case_id=self.task["case_id"],
            dataset=self.task["dataset"],
            system=self.task["system"],
            inject_time=int(self.task["inject_time"]),
            window_start=int(self.task["standard_window"]["start"]),
            window_end=int(self.task["standard_window"]["end"]),
            available_modalities=sorted(desc.get("telemetry", {}).keys()),
            candidate_services=list(self.task["candidate_services"]),
            n_candidate_metrics=int(desc.get("n_candidate_metrics", 0)),
        )

    def call_tool(self, tool_name: str, args: dict[str, Any] | None = None) -> EvidenceRecord:
        """Execute a single bounded, read-only RCAEval tool and mint an EvidenceRecord."""
        if tool_name not in self.READ_ONLY_TOOLS:
            raise PermissionError(
                f"Tool {tool_name!r} is not permitted in read-only observation toolkit"
            )
        if self._seq >= self.max_calls:
            raise RuntimeError(
                f"Worker {self.worker_role!r} exceeded tool budget ({self.max_calls})"
            )

        self._seq += 1
        ev_id = f"ev-{self.worker_role}-r{self.round_num}-a{self.attempt}-{self._seq:02d}"
        clean_args = dict(args or {})
        started = time.perf_counter()
        raw_result = self._tk.call(tool_name, clean_args)
        duration_ms = round((time.perf_counter() - started) * 1000)

        sanitized = _sanitize_value(raw_result)
        ok = "error" not in sanitized
        error = str(sanitized["error"]) if not ok else None
        facts, services = _extract_numeric_facts(
            tool_name, sanitized, self._candidate_services
        )
        record = EvidenceRecord(
            evidence_id=ev_id,
            worker_role=self.worker_role,
            round_num=self.round_num,
            attempt=self.attempt,
            tool_name=tool_name,
            args=clean_args,
            ok=ok,
            error=error,
            duration_ms=duration_ms,
            result=sanitized,
            numeric_facts=facts,
            referenced_services=services,
            timestamp=utc_now_iso(),
        )
        self.records.append(record)
        return record
