import {
  Background,
  Controls,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import type { GraphNodeKey, LiveRunView, NodeLiveState } from '../state/runReducer';
import type { NodeStatus } from '../types';
import { StatusBadge } from './StatusBadge';

interface FlowNodeData extends Record<string, unknown> {
  nodeKey: string;
  label: string;
  subtitle: string;
  live: NodeLiveState;
  selected: boolean;
  onSelect: (key: string) => void;
}

function AgentGraphNode({ data }: NodeProps<Node<FlowNodeData>>) {
  const st = data.live;
  return (
    <div
      className={`flow-node ${data.selected ? 'selected' : ''}`}
      role="button"
      tabIndex={0}
      aria-label={`${data.label} (${st.status})`}
      onClick={() => data.onSelect(data.nodeKey)}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          data.onSelect(data.nodeKey);
        }
      }}
    >
      <Handle type="target" position={Position.Left} style={{ background: '#475569' }} />
      <div className="flow-node-head">
        <span className="flow-node-title">{data.label}</span>
        <StatusBadge status={st.status} />
      </div>
      <div style={{ fontSize: '0.73rem', color: 'var(--text-secondary)' }}>{data.subtitle}</div>
      <div className="flow-node-meta mono">
        <span>
          r{st.roundNum} · a{st.attempt || 0}
        </span>
        <span>
          {st.reusedFromCheckpoint
            ? 'cached-ckpt'
            : st.durationMs !== null
              ? `${st.durationMs}ms`
              : '--'}
        </span>
      </div>
      <Handle type="source" position={Position.Right} style={{ background: '#475569' }} />
    </div>
  );
}

const NODE_TYPES = { agentNode: AgentGraphNode };

function edgeStroke(status: NodeStatus): string {
  if (status === 'running' || status === 'retrying') return '#38bdf8';
  if (status === 'succeeded') return '#22c55e';
  if (status === 'failed' || status === 'rejected') return '#ef4444';
  if (status === 'degraded' || status === 'abstained') return '#f97316';
  return '#334155';
}

export function ExecutionGraph({
  live,
  selectedNode,
  onSelectNode,
  architecture = 'multi_agent',
}: {
  live: LiveRunView;
  architecture?: 'single_agent' | 'multi_agent';
  selectedNode: string;
  onSelectNode: (node: string) => void;
}) {
  const n = live.nodes;
  const single = (live.summary?.architecture ?? architecture) === 'single_agent';

  const makeNode = (
    id: GraphNodeKey,
    label: string,
    subtitle: string,
    x: number,
    y: number,
  ): Node<FlowNodeData> => ({
    id,
    type: 'agentNode',
    position: { x, y },
    data: {
      nodeKey: id,
      label,
      subtitle,
      live: n[id],
      selected: selectedNode === id,
      onSelect: onSelectNode,
    },
  });

  const nodes: Node<FlowNodeData>[] = single ? [makeNode('baseline', 'Local Investigator', 'Metrics, logs & traces', 20, 50)] : [
    makeNode('planner', 'Planner', 'Decompose & dispatch', 20, 125),
    makeNode('metrics', 'Metrics Agent', 'BARO & series spikes', 260, 15),
    makeNode('logs', 'Logs Agent', 'Templates & errors', 260, 125),
    makeNode('traces', 'Traces Agent', 'Call graph & p90', 260, 235),
    makeNode('aggregate', 'Aggregate & Verify', 'Vocab, IDs & numbers', 515, 125),
    makeNode('judge', 'Judge Agent', 'Synthesis & decision', 755, 125),
  ];

  const workerIds: Array<'metrics' | 'logs' | 'traces'> = ['metrics', 'logs', 'traces'];
  const edges: Edge[] = single ? [] : [
    ...workerIds.map((w) => ({
      id: `planner-${w}`,
      source: 'planner',
      target: w,
      animated: n[w].status === 'running' || n[w].status === 'retrying',
      style: { stroke: edgeStroke(n.planner.status), strokeWidth: 1.75 },
      markerEnd: { type: MarkerType.ArrowClosed, color: edgeStroke(n.planner.status) },
    })),
    ...workerIds.map((w) => ({
      id: `${w}-aggregate`,
      source: w,
      target: 'aggregate',
      animated: n[w].status === 'running',
      style: { stroke: edgeStroke(n[w].status), strokeWidth: 1.75 },
      markerEnd: { type: MarkerType.ArrowClosed, color: edgeStroke(n[w].status) },
    })),
    {
      id: 'aggregate-judge',
      source: 'aggregate',
      target: 'judge',
      animated: n.judge.status === 'running' || n.judge.status === 'retrying',
      style: { stroke: edgeStroke(n.aggregate.status), strokeWidth: 1.75 },
      markerEnd: { type: MarkerType.ArrowClosed, color: edgeStroke(n.aggregate.status) },
    },
    ...live.reinvestigatedTargets
      .filter((t): t is 'metrics' | 'logs' | 'traces' =>
        t === 'metrics' || t === 'logs' || t === 'traces',
      )
      .map((target) => ({
        id: `reinvestigate-${target}`,
        source: 'judge',
        target,
        label: 're-investigate',
        animated: true,
        style: { stroke: '#f59e0b', strokeDasharray: '5 4', strokeWidth: 2 },
        labelStyle: { fill: '#fcd34d', fontSize: 11 },
        labelBgStyle: { fill: '#10151e' },
        markerEnd: { type: MarkerType.ArrowClosed, color: '#f59e0b' },
      })),
  ];

  return (
    <div className="graph-stage" aria-label={single ? "Single-agent execution topology" : "LangGraph multi-agent execution topology"}>
      <ReactFlow
        key={single ? 'single' : 'multi'}
        nodes={nodes}
        edges={edges}
        nodeTypes={NODE_TYPES}
        fitView
        fitViewOptions={{ padding: 0.16 }}
        nodesDraggable={false}
        nodesConnectable={false}
        proOptions={{ hideAttribution: true }}
      >
        <Background color="#1e2736" gap={20} size={1} />
        <Controls showInteractive={false} />
      </ReactFlow>
    </div>
  );
}
