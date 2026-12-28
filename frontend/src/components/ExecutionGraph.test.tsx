import { render, screen } from '@testing-library/react';
import { test, expect, vi } from 'vitest';
import { createInitialLiveView, applyRunEvent } from '../state/runReducer';
import { ExecutionGraph } from './ExecutionGraph';
vi.mock('@xyflow/react', () => ({
  ReactFlow: ({nodes, edges}: any) => <div>{nodes.map((n: any) => <span key={n.id}>{n.data.label} {n.data.live.status}</span>)}<span>edges {edges.length}</span></div>,
  Background: () => null, Controls: () => null, Handle: () => null,
  MarkerType: {ArrowClosed: 'arrow'}, Position: {Left: 'left', Right: 'right'},
}));
test('single-agent execution shows only its investigator and completion state', () => {
  let live = createInitialLiveView();
  live = applyRunEvent(live, {seq: 1, node: 'baseline', event_type: 'run_completed', status: 'succeeded', run_id: 'test', thread_id: 'test', timestamp: '', monotonic_ms: 23, attempt: 1, round_num: 1, message: 'Done', details: {}});
  render(<ExecutionGraph live={live} architecture="single_agent" selectedNode="baseline" onSelectNode={() => {}} />);
  expect(screen.getByText('Local Investigator succeeded')).toBeInTheDocument();
  expect(screen.queryByText('Planner')).not.toBeInTheDocument();
  expect(screen.getByText('edges 0')).toBeInTheDocument();
});
