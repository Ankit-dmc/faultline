import type {
  BlindCaseSummary,
  CohortMetadata,
  EvalResultsResponse,
  FailureInjectionConfig,
  HealthInfo,
  RunEvent,
  RunSummary,
} from './types';

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export function getHealth(): Promise<HealthInfo> {
  return fetchJson('/api/health');
}

export function getCases(): Promise<{ cases: BlindCaseSummary[]; cohort: CohortMetadata | null }> {
  return fetchJson('/api/cases');
}

export function listRuns(limit = 30): Promise<{ runs: RunSummary[] }> {
  return fetchJson(`/api/runs?limit=${limit}`);
}

export function getRun(runId: string): Promise<RunSummary> {
  return fetchJson(`/api/runs/${encodeURIComponent(runId)}`);
}

export function startRun(payload: {
  case_id: string;
  provider: 'fixture' | 'gemini';
  architecture: 'multi_agent' | 'single_agent';
  failure_injection: FailureInjectionConfig;
  interrupt_before?: string[];
  max_reinvestigations?: number;
}): Promise<{ run_id: string; thread_id: string; status: string }> {
  return fetchJson('/api/runs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function resumeRun(
  runId: string,
  clearInterruption = true,
): Promise<{ run_id: string; thread_id: string; status: string }> {
  return fetchJson(
    `/api/runs/${encodeURIComponent(runId)}/resume?clear_interruption=${clearInterruption}`,
    { method: 'POST' },
  );
}

export function getEvalResults(): Promise<EvalResultsResponse> {
  return fetchJson('/api/eval/results');
}

export function subscribeRunEvents(
  runId: string,
  onEvent: (ev: RunEvent) => void,
  onEnd: () => void,
  onError: (err: unknown) => void,
): () => void {
  const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events`);
  const eventTypes = [
    'run_started',
    'node_started',
    'tool_called',
    'node_retrying',
    'node_timed_out',
    'node_failed',
    'validation_failed',
    'node_succeeded',
    'node_degraded',
    'node_interrupted',
    'checkpoint_saved',
    'checkpoint_resumed',
    'reinvestigation_requested',
    'run_completed',
    'run_abstained',
    'run_failed',
  ];

  const handle = (raw: MessageEvent) => {
    try {
      const parsed = JSON.parse(raw.data) as RunEvent;
      onEvent(parsed);
      if (
        parsed.event_type === 'run_completed' ||
        parsed.event_type === 'run_abstained' ||
        parsed.event_type === 'run_failed' ||
        parsed.event_type === 'checkpoint_saved'
      ) {
        es.close();
        onEnd();
      }
    } catch (err) {
      onError(err);
    }
  };

  for (const t of eventTypes) {
    es.addEventListener(t, handle);
  }
  es.onerror = () => {
    // EventSource fires error cleanly when server closes stream at end of run
    if (es.readyState === EventSource.CLOSED) {
      onEnd();
    } else {
      es.close();
      onEnd();
    }
  };

  return () => es.close();
}
