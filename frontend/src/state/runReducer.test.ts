import { describe, expect, it } from 'vitest';
import {
  applyRunEvent,
  createInitialLiveView,
  hydrateFromRunSummary,
} from './runReducer';
import type { RunEvent, RunSummary } from '../types';

function makeEvent(seq: number, partial: Partial<RunEvent>): RunEvent {
  return {
    seq,
    run_id: 'run-test-1',
    thread_id: 'thread-1',
    timestamp: '2026-12-24T00:00:00Z',
    monotonic_ms: seq * 10,
    node: 'graph',
    event_type: 'run_started',
    attempt: 1,
    round_num: 1,
    status: 'running',
    message: `event ${seq}`,
    details: {},
    ...partial,
  };
}

describe('runReducer state consistency with backend SSE events', () => {
  it('tracks parallel workers, retries, and reinvestigation targets from events', () => {
    let state = createInitialLiveView();
    state = applyRunEvent(state, makeEvent(1, { event_type: 'run_started', status: 'running' }));
    state = applyRunEvent(
      state,
      makeEvent(2, { node: 'metrics_worker', event_type: 'node_retrying', status: 'retrying', attempt: 1 }),
    );
    state = applyRunEvent(
      state,
      makeEvent(3, {
        node: 'metrics_worker',
        event_type: 'node_succeeded',
        status: 'succeeded',
        attempt: 2,
        details: { duration_ms: 42 },
      }),
    );
    state = applyRunEvent(
      state,
      makeEvent(4, {
        node: 'judge',
        event_type: 'reinvestigation_requested',
        status: 'succeeded',
        details: { reinvestigate_targets: ['logs'] },
      }),
    );
    state = applyRunEvent(
      state,
      makeEvent(5, { node: 'graph', event_type: 'run_completed', status: 'degraded' }),
    );

    expect(state.nodes.metrics.status).toBe('succeeded');
    expect(state.nodes.metrics.attempt).toBe(2);
    expect(state.nodes.metrics.durationMs).toBe(42);
    expect(state.reinvestigatedTargets).toEqual(['logs']);
    expect(state.runStatus).toBe('degraded');
    expect(state.events).toHaveLength(5);
  });

  it('marks checkpoint-reused nodes when hydrating resumed RunSummary', () => {
    const summary: RunSummary = {
      run_id: 'run-resumed',
      thread_id: 'thread-resumed',
      case_id: 're2-ob-0001',
      system: 'Online Boutique',
      architecture: 'multi_agent',
      provider: 'fixture',
      model_id: 'offline-deterministic-fixture',
      is_fixture: true,
      status: 'succeeded',
      failure_injection: {
        target_node: null,
        mode: 'none',
        invalid_variant: 'nonexistent_evidence_id',
        timeout_delay_s: 1,
        worker_timeout_s: 1,
        recovery_enabled: true,
        max_attempts: 3,
        fail_attempts: null,
        clear_on_resume: true,
      },
      started_at: '2026-12-24T00:00:00Z',
      finished_at: '2026-12-24T00:00:01Z',
      wall_time_ms: 450,
      executed_nodes: ['logs_worker', 'aggregate', 'judge'],
      reused_nodes: ['planner', 'metrics_worker', 'traces_worker'],
      node_statuses: {
        planner: 'succeeded',
        metrics: 'succeeded',
        logs: 'succeeded',
        traces: 'succeeded',
        aggregate: 'succeeded',
        judge: 'succeeded',
      },
      planner: null,
      worker_reports: [],
      validation: null,
      verdict: null,
      evidence: [],
      events: [],
      usage: {
        input_tokens: 0,
        output_tokens: 0,
        total_tokens: 0,
        llm_calls: 5,
        tool_calls: 12,
        estimated_cost_usd: 0,
        is_fixture: true,
        model_id: 'offline-deterministic-fixture',
      },
      checkpoint_available: true,
      error_details: null,
    };

    const view = hydrateFromRunSummary(summary);
    expect(view.nodes.planner.reusedFromCheckpoint).toBe(true);
    expect(view.nodes.metrics.reusedFromCheckpoint).toBe(true);
    expect(view.nodes.traces.reusedFromCheckpoint).toBe(true);
    expect(view.nodes.logs.reusedFromCheckpoint).toBe(false);
  });
});
