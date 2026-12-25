"""Frozen deterministic cohort selection (kept strictly in the evaluation layer)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from RCAEval.agent.predictions import load_answers

from faultline.telemetry.dataset import verify_blind_export


def build_and_freeze_cohort(
    *,
    tasks_dir: Path,
    answers_path: Path,
    cohort_path: Path,
    dataset_revision: str,
    n_scored: int = 12,
    n_dev: int = 3,
    force: bool = False,
) -> dict[str, Any]:
    """Select deterministic scored (12) and dev (3) cohorts spanning all fault types.

    Never reads or peeks at agent scores; selection depends purely on blind case order
    and stratified fault/service coverage in answers.jsonl.
    """
    if cohort_path.is_file() and not force:
        return json.loads(cohort_path.read_text(encoding="utf-8"))

    export_info = verify_blind_export(tasks_dir)
    answers = load_answers(str(answers_path))
    by_fault: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in answers:
        by_fault[row["fault"]].append(row)

    faults = sorted(by_fault.keys())
    scored: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    used_service_fault: set[tuple[str, str]] = set()

    # Round-robin across fault types choosing diverse services deterministically
    per_fault = max(1, n_scored // max(1, len(faults)))
    for round_idx in range(per_fault):
        for fault in faults:
            candidates = sorted(by_fault[fault], key=lambda r: r["case_id"])
            picked = None
            # Prefer a service not yet picked in this fault / overall
            for cand in candidates:
                if cand["case_id"] in used_ids:
                    continue
                if (cand["service"], fault) not in used_service_fault:
                    picked = cand
                    break
            if picked is None:
                for cand in candidates:
                    if cand["case_id"] not in used_ids:
                        picked = cand
                        break
            if picked is not None and len(scored) < n_scored:
                scored.append(picked)
                used_ids.add(picked["case_id"])
                used_service_fault.add((picked["service"], fault))

    # Pick disjoint development cases spanning different fault types/services
    dev: list[dict[str, Any]] = []
    for fault in faults:
        if len(dev) >= n_dev:
            break
        for cand in sorted(by_fault[fault], key=lambda r: r["case_id"]):
            if cand["case_id"] not in used_ids:
                dev.append(cand)
                used_ids.add(cand["case_id"])
                break

    cohort = {
        "schema_version": 1,
        "dataset": answers[0]["dataset"] if answers else "re2-ob",
        "dataset_revision": dataset_revision,
        "full_dataset_n_cases": export_info["n_cases"],
        "fault_types": faults,
        "scored_case_ids": [c["case_id"] for c in scored],
        "dev_case_ids": [c["case_id"] for c in dev],
        "scored_distribution": {
            f: sum(1 for c in scored if c["fault"] == f) for f in faults
        },
        "frozen": True,
    }
    cohort_path.parent.mkdir(parents=True, exist_ok=True)
    cohort_path.write_text(json.dumps(cohort, indent=2), encoding="utf-8")
    return cohort
