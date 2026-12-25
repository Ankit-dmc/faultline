"""SQLite persistence for FaultLine runs, timelines, and live SSE event broadcasting."""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from pathlib import Path
from typing import AsyncIterator

import aiosqlite

from faultline.schemas import RunEvent, RunSummary


class RunStore:
    """Async SQLite repository for RunSummary records and RunEvent streams."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._subscribers: dict[str, set[asyncio.Queue[RunEvent | None]]] = defaultdict(set)
        self._init_lock = asyncio.Lock()
        self._initialized = False

    async def init(self) -> None:
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute(
                    """
                    CREATE TABLE IF NOT EXISTS runs (
                        run_id TEXT PRIMARY KEY,
                        thread_id TEXT NOT NULL,
                        case_id TEXT NOT NULL,
                        architecture TEXT NOT NULL,
                        provider TEXT NOT NULL,
                        status TEXT NOT NULL,
                        started_at TEXT NOT NULL,
                        finished_at TEXT,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                await db.execute(
                    """
                    CREATE TABLE IF NOT EXISTS run_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL,
                        seq INTEGER NOT NULL,
                        timestamp TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                await db.execute(
                    "CREATE INDEX IF NOT EXISTS idx_run_events_run_id ON run_events(run_id, seq)"
                )
                await db.commit()
            self._initialized = True

    async def save_run(self, summary: RunSummary) -> None:
        await self.init()
        payload = summary.model_dump_json()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO runs (
                    run_id, thread_id, case_id, architecture, provider,
                    status, started_at, finished_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status=excluded.status,
                    finished_at=excluded.finished_at,
                    payload_json=excluded.payload_json
                """,
                (
                    summary.run_id,
                    summary.thread_id,
                    summary.case_id,
                    summary.architecture,
                    summary.provider,
                    summary.status,
                    summary.started_at,
                    summary.finished_at,
                    payload,
                ),
            )
            await db.commit()

    async def get_run(self, run_id: str) -> RunSummary | None:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT payload_json FROM runs WHERE run_id = ?", (run_id,)
            ) as cur:
                row = await cur.fetchone()
        if row is None:
            return None
        return RunSummary.model_validate_json(row[0])

    async def list_runs(self, limit: int = 50) -> list[RunSummary]:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT payload_json FROM runs ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ) as cur:
                rows = await cur.fetchall()
        return [RunSummary.model_validate_json(r[0]) for r in rows]

    async def append_event(self, event: RunEvent) -> None:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO run_events (run_id, seq, timestamp, payload_json) VALUES (?, ?, ?, ?)",
                (event.run_id, event.seq, event.timestamp, event.model_dump_json()),
            )
            await db.commit()
        for q in list(self._subscribers.get(event.run_id, ())):
            await q.put(event)

    async def get_events(self, run_id: str) -> list[RunEvent]:
        await self.init()
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT payload_json FROM run_events WHERE run_id = ? ORDER BY seq ASC",
                (run_id,),
            ) as cur:
                rows = await cur.fetchall()
        return [RunEvent.model_validate_json(r[0]) for r in rows]

    async def close_stream(self, run_id: str) -> None:
        for q in list(self._subscribers.get(run_id, ())):
            await q.put(None)

    async def subscribe(self, run_id: str) -> AsyncIterator[RunEvent]:
        """Yield historical events for run_id then stream live events until completion."""
        queue: asyncio.Queue[RunEvent | None] = asyncio.Queue()
        self._subscribers[run_id].add(queue)
        try:
            existing = await self.get_events(run_id)
            seen_seqs = set()
            for ev in existing:
                seen_seqs.add(ev.seq)
                yield ev

            run = await self.get_run(run_id)
            if run and run.status in ("succeeded", "failed", "degraded", "abstained", "interrupted"):
                return

            while True:
                ev = await queue.get()
                if ev is None:
                    break
                if ev.seq not in seen_seqs:
                    seen_seqs.add(ev.seq)
                    yield ev
                    if ev.event_type in ("run_completed", "run_abstained", "run_failed", "node_interrupted"):
                        # Drain any final summary writes cleanly
                        if ev.event_type != "node_interrupted":
                            break
        finally:
            self._subscribers[run_id].discard(queue)
            if not self._subscribers[run_id]:
                self._subscribers.pop(run_id, None)
