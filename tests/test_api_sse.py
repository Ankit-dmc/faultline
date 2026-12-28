"""Verify FastAPI routes, SSE event stream, and frontend-consumable run state."""

from __future__ import annotations

import json

from httpx import ASGITransport, AsyncClient

from faultline.api.app import create_app


async def test_api_run_sse_and_state_consistency(synthetic_blind_env) -> None:
    app = create_app(synthetic_blind_env["settings"])
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["dataset"]["n_cases"] == 1

        cases = await client.get("/api/cases")
        assert cases.status_code == 200
        assert cases.json()["cases"][0]["case_id"] == "re2-ob-0001"

        run_resp = await client.post(
            "/api/runs?wait=true",
            json={
                "case_id": "re2-ob-0001",
                "provider": "fixture",
                "architecture": "multi_agent",
                "failure_injection": {
                    "target_node": "metrics",
                    "mode": "transient_error",
                    "recovery_enabled": True,
                    "max_attempts": 3,
                    "fail_attempts": 1,
                },
            },
        )
        assert run_resp.status_code == 200
        run_data = run_resp.json()
        run_id = run_data["run_id"]
        assert run_data["status"] == "succeeded"

        # Stream persisted SSE events and verify they reconstruct node statuses consistently
        sse_events = []
        async with client.stream("GET", f"/api/runs/{run_id}/events") as stream:
            assert stream.status_code == 200
            async for line in stream.aiter_lines():
                if line.startswith("data:"):
                    sse_events.append(json.loads(line[len("data:"):].strip()))

        assert len(sse_events) >= 5
        assert any(e["event_type"] == "run_started" for e in sse_events)
        assert any(e["event_type"] == "node_retrying" for e in sse_events)
        assert any(e["event_type"] == "run_completed" for e in sse_events)

        fetched = await client.get(f"/api/runs/{run_id}")
        assert fetched.status_code == 200
        assert fetched.json()["verdict"]["ranked_services"] == run_data["verdict"]["ranked_services"]


async def test_resumed_stream_excludes_old_checkpoint(synthetic_blind_env):
    app = create_app(synthetic_blind_env['settings'])
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        paused = (await client.post('/api/runs?wait=true', json={
            'case_id': 're2-ob-0001', 'provider': 'fixture',
            'interrupt_before': ['judge'],
        })).json()
        url = '/api/runs/' + paused['run_id']
        prior = (await client.get(url + '/events')).text
        events = [json.loads(line[5:]) for line in prior.splitlines() if line.startswith('data:')]
        cursor = max(e['seq'] for e in events)
        resumed = await client.post(url + '/resume?wait=true')
        assert resumed.status_code == 200
        stream = (await client.get(url + '/events?after=' + str(cursor))).text
        assert 'checkpoint_resumed' in stream
        assert 'checkpoint_saved' not in stream
        assert 'run_completed' in stream


async def test_async_resume_marks_running_before_response(synthetic_blind_env, monkeypatch):
    import asyncio
    import importlib
    module = importlib.import_module('faultline.api.app')
    app = create_app(synthetic_blind_env['settings'])
    gate = asyncio.Event()
    real_resume = module.resume_run
    async def delayed_resume(**kwargs):
        await gate.wait()
        return await real_resume(**kwargs)
    monkeypatch.setattr(module, 'resume_run', delayed_resume)
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
        paused = (await client.post('/api/runs?wait=true', json={
            'case_id': 're2-ob-0001', 'provider': 'fixture', 'interrupt_before': ['judge'],
        })).json()
        url = '/api/runs/' + paused['run_id']
        assert (await client.post(url + '/resume')).status_code == 200
        assert (await client.get(url)).json()['status'] == 'running'
        assert (await client.post(url + '/resume')).status_code == 409
        task = app.state.active_tasks[paused['run_id']]
        gate.set()
        await task
