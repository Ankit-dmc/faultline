"""Shared pytest fixtures building a clean blind RCAEval-compatible test case."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from faultline.config import Settings


@pytest.fixture()
def synthetic_blind_env(tmp_path: Path) -> dict[str, Path]:
    """Create a minimal blind RE2-OB-shaped task directory plus isolated answers."""
    tasks_dir = tmp_path / "agent_tasks" / "re2-ob"
    case_id = "re2-ob-0001"
    case_dir = tasks_dir / "cases" / case_id
    case_dir.mkdir(parents=True)

    inject_time = 1700000600
    start = inject_time - 600
    end = inject_time + 600
    services = [
        "frontend",
        "checkoutservice",
        "cartservice",
        "paymentservice",
        "currencyservice",
    ]

    # metrics.csv: 1-second samples where checkoutservice_cpu spikes strongly after inject_time
    metrics_rows = []
    for offset in range(-60, 60):
        t = inject_time + offset
        spike = 88.0 if offset >= 0 else 14.0
        metrics_rows.append(
            {
                "time": t,
                "frontend_cpu": 12.0 + (offset % 3),
                "frontend_latency-90": 45.0 if offset < 0 else 290.0,
                "checkoutservice_cpu": spike,
                "checkoutservice_latency-90": 18.0 if offset < 0 else 240.0,
                "cartservice_cpu": 11.0,
                "paymentservice_cpu": 9.0,
                "currencyservice_cpu": 8.0,
            }
        )
    with (case_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metrics_rows)

    # logs.csv + logts.csv + log_templates.json
    log_rows = [
        {"timestamp": inject_time - 20, "container_name": "frontend", "message": "GET /cart 200 ok"},
        {"timestamp": inject_time + 5, "container_name": "checkoutservice", "message": "context deadline exceeded calling payment"},
        {"timestamp": inject_time + 10, "container_name": "checkoutservice", "message": "context deadline exceeded calling payment"},
        {"timestamp": inject_time + 12, "container_name": "checkoutservice", "message": "worker pool saturated cpu throttling"},
        {"timestamp": inject_time + 15, "container_name": "frontend", "message": "upstream checkout error rpc timeout"},
    ]
    with (case_dir / "logs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp", "container_name", "message"])
        writer.writeheader()
        writer.writerows(log_rows)

    with (case_dir / "logts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["time", "checkoutservice_1", "frontend_2"])
        writer.writeheader()
        for offset in (-45, -30, -15, 0, 15, 30):
            writer.writerow(
                {
                    "time": inject_time + offset,
                    "checkoutservice_1": 1 if offset < 0 else 18,
                    "frontend_2": 1 if offset < 0 else 6,
                }
            )
    (case_dir / "log_templates.json").write_text(
        json.dumps(
            {
                "1": {"template": "context deadline exceeded calling <*>"},
                "2": {"template": "upstream <*> error"},
            }
        ),
        encoding="utf-8",
    )

    # traces.csv + tracets_lat.csv + tracets_err.csv
    trace_rows = [
        {
            "startTime": (inject_time - 10) * 1_000_000,
            "serviceName": "frontend",
            "operationName": "HTTP POST /checkout",
            "spanID": "s1",
            "parentSpanID": "",
            "duration": 22_000,
            "statusCode": 0,
        },
        {
            "startTime": (inject_time - 10) * 1_000_000,
            "serviceName": "checkoutservice",
            "operationName": "PlaceOrder",
            "spanID": "s2",
            "parentSpanID": "s1",
            "duration": 15_000,
            "statusCode": 0,
        },
        {
            "startTime": (inject_time + 10) * 1_000_000,
            "serviceName": "frontend",
            "operationName": "HTTP POST /checkout",
            "spanID": "s3",
            "parentSpanID": "",
            "duration": 310_000,
            "statusCode": 2,
        },
        {
            "startTime": (inject_time + 10) * 1_000_000,
            "serviceName": "checkoutservice",
            "operationName": "PlaceOrder",
            "spanID": "s4",
            "parentSpanID": "s3",
            "duration": 285_000,
            "statusCode": 2,
        },
    ]
    with (case_dir / "traces.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trace_rows)

    for fname in ("tracets_lat.csv", "tracets_err.csv"):
        with (case_dir / fname).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["time", "checkoutservice_PlaceOrder", "frontend_checkout"])
            writer.writeheader()
            for offset in (-45, -30, -15, 0, 15, 30):
                writer.writerow(
                    {
                        "time": inject_time + offset,
                        "checkoutservice_PlaceOrder": 10.0 if offset < 0 else 280.0,
                        "frontend_checkout": 12.0 if offset < 0 else 300.0,
                    }
                )

    task = {
        "schema_version": 1,
        "case_id": case_id,
        "dataset": "re2-ob",
        "system": "Online Boutique",
        "inject_time": inject_time,
        "standard_window": {"start": start, "end": end},
        "files": {
            "metrics": "metrics.csv",
            "logs": "logs.csv",
            "logts": "logts.csv",
            "traces": "traces.csv",
            "tracets_lat": "tracets_lat.csv",
            "tracets_err": "tracets_err.csv",
            "log_templates": "log_templates.json",
        },
        "candidate_services": services,
        "candidate_indicators": [
            "frontend_cpu",
            "frontend_latency",
            "checkoutservice_cpu",
            "checkoutservice_latency",
            "cartservice_cpu",
            "paymentservice_cpu",
            "currencyservice_cpu",
        ],
    }
    (case_dir / "task.json").write_text(json.dumps(task, indent=2), encoding="utf-8")
    (tasks_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset": "re2-ob",
                "system": "Online Boutique",
                "n_cases": 1,
                "case_ids": [case_id],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Ground-truth answers stay outside tasks_dir
    answers_path = tmp_path / "agent_tasks" / "re2-ob.answers.jsonl"
    answers_path.write_text(
        json.dumps(
            {
                "case_id": case_id,
                "dataset": "re2-ob",
                "source": "checkoutservice_cpu/1",
                "service": "checkoutservice",
                "fault": "cpu",
                "indicator": "cpu",
                "answer_in_candidates": True,
                "indicator_in_candidates": True,
                "n_candidate_services": len(services),
                "n_candidate_indicators": 7,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    settings = Settings(
        FAULTLINE_PROVIDER="fixture",
        FAULTLINE_TASKS_DIR=tasks_dir,
        FAULTLINE_ANSWERS_PATH=answers_path,
        FAULTLINE_COHORT_PATH=tmp_path / "eval" / "cohort.json",
        FAULTLINE_DB_PATH=tmp_path / "runs" / "faultline.sqlite",
        FAULTLINE_CHECKPOINT_DB_PATH=tmp_path / "runs" / "checkpoints.sqlite",
        FAULTLINE_RETRY_INITIAL_S=0.01,
    )
    return {
        "tasks_dir": tasks_dir,
        "case_dir": case_dir,
        "answers_path": answers_path,
        "settings": settings,
        "case_id": case_id,
    }
