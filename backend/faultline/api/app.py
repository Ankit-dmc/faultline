"""FastAPI + SSE server driving the FaultLine investigation and evaluation UI."""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from faultline.config import PROJECT_ROOT, Settings, get_settings
from faultline.graph.runner import execute_run, resume_run
from faultline.schemas import InvestigationRequest, RunSummary
from faultline.storage import RunStore
from faultline.telemetry.dataset import list_blind_cases, load_cohort, verify_blind_export


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    store = RunStore(cfg.resolve_path(cfg.db_path))
    active_tasks: dict[str, asyncio.Task[RunSummary]] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await store.init()
        yield
        for task in list(active_tasks.values()):
            if not task.done():
                task.cancel()

    app = FastAPI(title="FaultLine API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = cfg
    app.state.store = store
    app.state.active_tasks = active_tasks

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        tasks_dir = cfg.resolve_path(cfg.tasks_dir)
        dataset_info: dict[str, Any] = {"ready": False, "n_cases": 0}
        if (tasks_dir / "manifest.json").is_file():
            try:
                dataset_info = {"ready": True, **verify_blind_export(tasks_dir)}
            except Exception as exc:
                dataset_info = {"ready": False, "error": str(exc)}
        import httpx
        local_ready = False
        try:
            async with httpx.AsyncClient(timeout=0.5, trust_env=False) as client:
                response = await client.get("http://127.0.0.1:11434/api/tags")
                response.raise_for_status()
                local_ready = any(m.get("name") == cfg.ollama_model for m in response.json().get("models", []))
        except (httpx.HTTPError, ValueError, TypeError):
            pass
        return {
            "status": "ok",
            "default_provider": cfg.provider,
            "ollama_configured": local_ready,
            "ollama_model": cfg.ollama_model,
            "dataset": dataset_info,
            "budgets": {
                "worker_timeout_s": cfg.worker_timeout_s,
                "max_attempts": cfg.max_attempts,
                "max_reinvestigations": cfg.max_reinvestigations,
                "recursion_limit": cfg.recursion_limit,
                "max_tool_calls_per_run": cfg.max_tool_calls_per_run,
                "max_llm_calls_per_run": cfg.max_llm_calls_per_run,
            },
        }

    @app.get("/api/cases")
    async def get_cases() -> dict[str, Any]:
        tasks_dir = cfg.resolve_path(cfg.tasks_dir)
        if not (tasks_dir / "manifest.json").is_file():
            raise HTTPException(
                status_code=503,
                detail="Blind RCAEval RE2-OB tasks directory not exported yet.",
            )
        cases = list_blind_cases(tasks_dir)
        cohort = load_cohort(cfg.resolve_path(cfg.cohort_path))
        return {
            "cases": [c.model_dump() for c in cases],
            "cohort": cohort,
        }

    @app.post("/api/runs")
    async def start_run(
        req: InvestigationRequest,
        wait: bool = Query(default=False),
    ) -> dict[str, Any]:
        provider_name = req.provider or cfg.provider
        if provider_name == "ollama" and req.architecture != "single_agent":
            raise HTTPException(status_code=400, detail="Local AI supports single_agent only; use fixture for multi-agent demos")
        run_id = f"run-{uuid.uuid4().hex[:10]}"
        thread_id = req.thread_id or f"thread-{run_id}"

        async def _runner() -> RunSummary:
            return await execute_run(
                case_id=req.case_id,
                settings=cfg,
                store=store,
                provider_name=provider_name,
                model_id=req.model_id,
                architecture=req.architecture,
                failure_config=req.failure_injection,
                run_id=run_id,
                thread_id=thread_id,
                interrupt_before=req.interrupt_before,
                max_reinvestigations=req.max_reinvestigations,
            )

        if wait:
            summary = await _runner()
            return summary.model_dump()

        task = asyncio.create_task(_runner())
        active_tasks[run_id] = task
        task.add_done_callback(lambda _t: active_tasks.pop(run_id, None))
        return {"run_id": run_id, "thread_id": thread_id, "status": "running"}

    @app.post("/api/runs/{run_id}/resume")
    async def resume_existing_run(
        run_id: str,
        wait: bool = Query(default=False),
        clear_interruption: bool = Query(default=True),
    ) -> dict[str, Any]:
        if run_id in active_tasks:
            raise HTTPException(status_code=409, detail="Run is already active")
        existing = await store.get_run(run_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
        if not existing.checkpoint_available:
            raise HTTPException(status_code=400, detail="No SQLite checkpoint available for run")

        async def _resumer() -> RunSummary:
            return await resume_run(
                run_id=run_id,
                settings=cfg,
                store=store,
                clear_interruption=clear_interruption,
            )

        if wait:
            summary = await _resumer()
            return summary.model_dump()

        await store.save_run(existing.model_copy(update={"status": "running"}))
        task = asyncio.create_task(_resumer())
        active_tasks[run_id] = task
        task.add_done_callback(lambda _t: active_tasks.pop(run_id, None))
        return {
            "run_id": run_id,
            "thread_id": existing.thread_id,
            "status": "running",
        }

    @app.get("/api/runs")
    async def list_recent_runs(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
        runs = await store.list_runs(limit=limit)
        return {"runs": [r.model_dump() for r in runs]}

    @app.get("/api/runs/{run_id}")
    async def get_run_detail(run_id: str) -> dict[str, Any]:
        run = await store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
        return run.model_dump()

    @app.get("/api/runs/{run_id}/events")
    async def stream_run_events(run_id: str, after: int = Query(default=0, ge=0)) -> EventSourceResponse:
        async def event_generator():
            async for ev in store.subscribe(run_id):
                if ev.seq <= after:
                    continue
                yield {
                    "event": ev.event_type,
                    "id": str(ev.seq),
                    "data": ev.model_dump_json(),
                }

        return EventSourceResponse(event_generator())

    @app.get("/api/eval/results")
    async def get_eval_results() -> dict[str, Any]:
        for rel in ("eval/results/summary.json", "eval/fixture_dry_run/summary.json"):
            candidate = PROJECT_ROOT / rel
            if candidate.is_file():
                data = json.loads(candidate.read_text(encoding="utf-8"))
                return {"available": True, "source_path": rel, **data}
        cohort = load_cohort(cfg.resolve_path(cfg.cohort_path))
        return {"available": False, "cohort": cohort}

    return app


app = create_app()
