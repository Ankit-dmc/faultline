import { useState } from 'react';
import type { RunSummary } from '../types';
import { StatusBadge } from './StatusBadge';

export function ComparisonView({ runs }: { runs: RunSummary[] }) {
  const defaultHealthy =
    runs.find((r) => r.failure_injection.mode === 'none' && r.status === 'succeeded')?.run_id ??
    runs[0]?.run_id ??
    '';
  const defaultFault =
    runs.find((r) => r.failure_injection.mode !== 'none')?.run_id ??
    runs[1]?.run_id ??
    defaultHealthy;

  const [leftId, setLeftId] = useState<string>(defaultHealthy);
  const [rightId, setRightId] = useState<string>(defaultFault);

  const left = runs.find((r) => r.run_id === leftId) ?? runs[0] ?? null;
  const right = runs.find((r) => r.run_id === rightId) ?? runs[1] ?? runs[0] ?? null;

  if (runs.length === 0) {
    return (
      <div className="panel panel-body">
        <p style={{ margin: 0, color: 'var(--text-muted)' }}>
          Run at least two investigations (e.g. a healthy run and an injected-failure run) to compare
          outcomes side by side.
        </p>
      </div>
    );
  }

  const renderRunCard = (label: string, run: RunSummary | null, id: string, onSelect: (v: string) => void) => (
    <section className="panel" aria-label={label}>
      <div className="panel-header">
        <h2 className="panel-title">{label}</h2>
        {run && <StatusBadge status={run.status} />}
      </div>
      <div className="panel-body">
        <div className="control-group">
          <label className="control-label" htmlFor={`cmp-${label}`}>
            Select Run
          </label>
          <select
            id={`cmp-${label}`}
            className="field-control mono"
            value={id}
            onChange={(e) => onSelect(e.target.value)}
          >
            {runs.map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {r.case_id} · {r.failure_injection.mode} · {r.status} ({r.wall_time_ms}ms)
              </option>
            ))}
          </select>
        </div>

        {run && (
          <div style={{ display: 'grid', gap: '0.65rem', fontSize: '0.8rem' }}>
            <div className="field-row">
              <div className="kpi-card">
                <div className="kpi-label">Decision</div>
                <div className="kpi-value mono">{run.verdict?.decision ?? run.status}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Wall Time</div>
                <div className="kpi-value mono">{run.wall_time_ms} ms</div>
              </div>
            </div>

            <div className="field-row">
              <div className="kpi-card">
                <div className="kpi-label">Tool / LLM Calls</div>
                <div className="kpi-value mono">
                  {run.usage.tool_calls} / {run.usage.llm_calls}
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Retries</div>
                <div className="kpi-value mono">
                  {run.events.filter((e) => e.event_type === 'node_retrying').length}
                </div>
              </div>
            </div>

            <div>
              <strong>Fault Config:</strong>{' '}
              <span className="mono">
                {run.failure_injection.mode}
                {run.failure_injection.target_node ? ` @ ${run.failure_injection.target_node}` : ''}
                {run.failure_injection.mode !== 'none'
                  ? ` (recovery=${run.failure_injection.recovery_enabled})`
                  : ''}
              </span>
            </div>

            <div>
              <strong>Top-3 Ranked Services:</strong>{' '}
              <span className="mono">
                {run.verdict?.ranked_services.slice(0, 3).join(', ') || 'Abstained / None'}
              </span>
            </div>

            <div>
              <strong>Node Statuses:</strong>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem', marginBlockStart: '0.35rem' }}>
                {Object.entries(run.node_statuses).map(([node, st]) => (
                  <span key={node} className="pill mono">
                    {node}: {st}
                  </span>
                ))}
              </div>
            </div>

            {run.verdict && run.verdict.unavailable_evidence.length > 0 && (
              <div className="banner banner-error">
                <strong>Missing Evidence:</strong> {run.verdict.unavailable_evidence.join('; ')}
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );

  return (
    <div className="compare-grid">
      {renderRunCard('Baseline / Healthy Run', left, left?.run_id ?? leftId, setLeftId)}
      {renderRunCard('Failure / Comparison Run', right, right?.run_id ?? rightId, setRightId)}
    </div>
  );
}
