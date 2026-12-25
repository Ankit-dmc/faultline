"""Dataset verification, blind case enumeration, and frozen cohort management."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from faultline.schemas import BlindCaseSummary
from faultline.telemetry.blind_toolkit import assert_blind_case_dir


def list_blind_cases(tasks_dir: Path) -> list[BlindCaseSummary]:
    """Enumerate all blind cases from task_dir/manifest.json without touching answers."""
    manifest_path = tasks_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Blind task manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summaries: list[BlindCaseSummary] = []
    for case_id in manifest.get("case_ids", []):
        case_dir = tasks_dir / "cases" / case_id
        task = assert_blind_case_dir(case_dir)
        files = task.get("files", {})
        modalities = sorted(
            k for k in files.keys() if (case_dir / files[k]).is_file()
        )
        summaries.append(
            BlindCaseSummary(
                case_id=task["case_id"],
                dataset=task["dataset"],
                system=task["system"],
                inject_time=int(task["inject_time"]),
                window_start=int(task["standard_window"]["start"]),
                window_end=int(task["standard_window"]["end"]),
                available_modalities=modalities,
                candidate_services=list(task["candidate_services"]),
                n_candidate_metrics=len(task.get("candidate_indicators", [])),
            )
        )
    return summaries


def get_case_dir(tasks_dir: Path, case_id: str) -> Path:
    """Resolve and validate a single blind case directory."""
    if "/" in case_id or "\\" in case_id or ".." in case_id:
        raise ValueError(f"Invalid case_id: {case_id!r}")
    case_dir = tasks_dir / "cases" / case_id
    assert_blind_case_dir(case_dir)
    return case_dir


def verify_blind_export(tasks_dir: Path) -> dict[str, Any]:
    """Verify blind task export integrity, case count, and modality availability."""
    cases = list_blind_cases(tasks_dir)
    modality_counts: dict[str, int] = defaultdict(int)
    systems: set[str] = set()
    for c in cases:
        systems.add(c.system)
        for mod in c.available_modalities:
            modality_counts[mod] += 1
    return {
        "tasks_dir": str(tasks_dir),
        "n_cases": len(cases),
        "systems": sorted(systems),
        "modality_counts": dict(sorted(modality_counts.items())),
        "all_have_metrics": modality_counts.get("metrics", 0) == len(cases),
        "all_have_logs": modality_counts.get("logs", 0) == len(cases),
        "all_have_traces": modality_counts.get("traces", 0) == len(cases),
    }


def load_cohort(cohort_path: Path) -> dict[str, Any] | None:
    """Load frozen cohort specification if present."""
    if not cohort_path.is_file():
        return None
    return json.loads(cohort_path.read_text(encoding="utf-8"))
