import type { NodeStatus, RunEvent, RunSummary } from '../types';

export type GraphNodeKey = 'planner' | 'metrics' | 'logs' | 'traces' | 'aggregate' | 'judge' | 'baseline';

export interface NodeLiveState {
  status: NodeStatus;
  attempt: number;
  roundNum: number;
  durationMs: number | null;
  lastMessage: string;
  reusedFromCheckpoint: boolean;
}

export interface LiveRunView {
  runId: string | null;
  runStatus: NodeStatus;
  nodes: Record<GraphNodeKey, NodeLiveState>;
  events: RunEvent[];
  reinvestigatedTargets: string[];
  summary: RunSummary | null;
}

const INITIAL_NODE = (): NodeLiveState => ({
  status: 'queued',
  attempt: 0,
  roundNum: 1,
  durationMs: null,
  lastMessage: 'Waiting',
  reusedFromCheckpoint: false,
});

export function createInitialLiveView(): LiveRunView {
  return {
    runId: null,
    runStatus: 'queued',
    nodes: {
      baseline: INITIAL_NODE(),
      planner: INITIAL_NODE(),
      metrics: INITIAL_NODE(),
      logs: INITIAL_NODE(),
      traces: INITIAL_NODE(),
      aggregate: INITIAL_NODE(),
      judge: INITIAL_NODE(),
    },
    events: [],
    reinvestigatedTargets: [],
    summary: null,
  };
}

export function mapNodeName(rawNode: string): GraphNodeKey | null {
  if (rawNode === 'baseline') return 'baseline';
  if (rawNode === 'planner') return 'planner';
  if (rawNode === 'metrics' || rawNode === 'metrics_worker') return 'metrics';
  if (rawNode === 'logs' || rawNode === 'logs_worker') return 'logs';
  if (rawNode === 'traces' || rawNode === 'traces_worker') return 'traces';
  if (rawNode === 'aggregate') return 'aggregate';
  if (rawNode === 'judge') return 'judge';
  return null;
}

export function applyRunEvent(state: LiveRunView, ev: RunEvent): LiveRunView {
  if (state.events.some((existing) => existing.seq === ev.seq)) {
    return state;
  }
  const events = [...state.events, ev].sort((a, b) => a.seq - b.seq);
  const nodes = { ...state.nodes };
  let runStatus = state.runStatus;
  let reinvestigatedTargets = state.reinvestigatedTargets;

  if (ev.event_type === 'run_started' || ev.event_type === 'checkpoint_resumed') {
    runStatus = 'running';
  } else if (ev.event_type === 'run_completed' && ev.status) {
    runStatus = ev.status;
  } else if (ev.event_type === 'run_abstained') {
    runStatus = 'abstained';
  } else if (ev.event_type === 'run_failed') {
    runStatus = 'failed';
  } else if (ev.event_type === 'checkpoint_saved') {
    runStatus = 'interrupted';
  }

  if (ev.event_type === 'reinvestigation_requested') {
    const targets = ev.details?.reinvestigate_targets;
    if (Array.isArray(targets)) {
      reinvestigatedTargets = targets.map(String);
    }
  }

  const key = mapNodeName(ev.node);
  if (key) {
    const prev = nodes[key];
    const durationVal =
      typeof ev.details?.duration_ms === 'number' ? ev.details.duration_ms : prev.durationMs;
    nodes[key] = {
      ...prev,
      status: ev.status ?? prev.status,
      attempt: Math.max(prev.attempt, ev.attempt || 1),
      roundNum: Math.max(prev.roundNum, ev.round_num || 1),
      durationMs: durationVal,
      lastMessage: ev.message,
      reusedFromCheckpoint: false,
    };
  }

  return {
    ...state,
    runId: ev.run_id,
    runStatus,
    nodes,
    events,
    reinvestigatedTargets,
  };
}

export function hydrateFromRunSummary(summary: RunSummary): LiveRunView {
  let view = createInitialLiveView();
  view.runId = summary.run_id;
  for (const ev of summary.events) {
    view = applyRunEvent(view, ev);
  }
  view.runStatus = summary.status;
  view.summary = summary;

  const nodes = { ...view.nodes };
  if (summary.architecture === 'single_agent') {
    nodes.baseline = { ...nodes.baseline, status: summary.status, durationMs: summary.wall_time_ms };
  }
  for (const [k, st] of Object.entries(summary.node_statuses)) {
    const key = mapNodeName(k);
    if (key) {
      nodes[key] = {
        ...nodes[key],
        status: st,
      };
    }
  }
  for (const reused of summary.reused_nodes) {
    const key = mapNodeName(reused);
    if (key) {
      nodes[key] = {
        ...nodes[key],
        reusedFromCheckpoint: true,
      };
    }
  }
  for (const rep of summary.worker_reports) {
    const key = mapNodeName(rep.role);
    if (key) {
      nodes[key] = {
        ...nodes[key],
        status: rep.status,
        attempt: Math.max(nodes[key].attempt, rep.attempt),
        roundNum: Math.max(nodes[key].roundNum, rep.round_num),
        durationMs: rep.duration_ms,
      };
    }
  }
  if (summary.planner) {
    nodes.planner = {
      ...nodes.planner,
      status: summary.planner.status,
      attempt: summary.planner.attempt,
      durationMs: summary.planner.duration_ms,
    };
  }
  if (summary.verdict?.reinvestigate_targets?.length) {
    view.reinvestigatedTargets = summary.verdict.reinvestigate_targets;
  }

  return {
    ...view,
    nodes,
  };
}
