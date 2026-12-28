import { useMemo, useState } from 'react';
import type { EvalResultsResponse } from '../types';
import { StatusBadge } from './StatusBadge';

export function EvaluationView({ evalData }: { evalData: EvalResultsResponse | null }) {
  const [configFilter, setConfigFilter] = useState<string>('all');
  const [faultFilter, setFaultFilter] = useState<string>('all');

  const perCaseFiltered = useMemo(() => {
    const rows = evalData?.per_case ?? [];
    return rows.filter(
      (r) =>
        (configFilter === 'all' || r.config === configFilter) &&
        (faultFilter === 'all' || r.fault === faultFilter),
    );
  }, [evalData, configFilter, faultFilter]);

  if (!evalData || !evalData.available) {
    return (
      <div className="panel panel-body">
        <h2 style={{ marginTop: 0 }}>Benchmark Evaluation Not Run Yet</h2>
        <p style={{ color: 'var(--text-secondary)' }}>
          Exported cohort results were not found. Run the evaluator locally using Ollama or the
          offline fixture dry-run:
        </p>
        <pre className="evidence-pre">
          PYTHONPATH=backend .venv/bin/python -m faultline.eval.runner --provider fixture --max-cases 1 --out eval/results
        </pre>
      </div>
    );
  }

  const manifest = evalData.manifest!;
  const metrics = evalData.metrics ?? [];
  const faults = Array.from(new Set((evalData.per_case ?? []).map((r) => r.fault))).sort();

  return (
    <div style={{ display: 'grid', gap: '1rem' }}>
      {manifest.is_fixture ? (
        <div className="banner banner-warn">
          <strong>Offline Fixture Dry-Run Results ({evalData.source_path}):</strong> These numbers
          were produced with <span className="mono">{manifest.model_id}</span> over the{' '}
          <strong>{manifest.scored_case_ids.length}-case frozen subset</strong> (out of{' '}
          {manifest.full_dataset_n_cases} full RE2-OB cases) to validate pipeline scoring and
          recovery—not real Ollama API accuracy. Run with an installed local Ollama model{' '}
          to populate live Ollama scores.
        </div>
      ) : (
        <div className="banner">
          <strong>Live Ollama Benchmark ({manifest.model_id}):</strong> Scored on{' '}
          {manifest.scored_case_ids.length} frozen cohort cases (subset of{' '}
          {manifest.full_dataset_n_cases} RE2-OB cases). Dataset revision:{' '}
          <span className="mono">{manifest.dataset_revision}</span>.
        </div>
      )}

      <div className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Configuration Comparison (n={manifest.scored_case_ids.length} Cohort)</h2>
          <span className="pill mono">{manifest.dataset}</span>
        </div>
        <div className="panel-body">
          <div className="table-wrapper" tabIndex={0} role="region" aria-label="Evaluation configuration metrics">
            <table className="data-table">
              <caption>
                Independent RCAEval service-level metrics (abstentions and failures scored as misses)
              </caption>
              <thead>
                <tr>
                  <th scope="col">Configuration</th>
                  <th scope="col">AC@1</th>
                  <th scope="col">AC@3</th>
                  <th scope="col">AC@1 (Answered)</th>
                  <th scope="col">Completion</th>
                  <th scope="col">Abstain</th>
                  <th scope="col">Recovery</th>
                  <th scope="col">Wrong Confident</th>
                  <th scope="col">Retries</th>
                  <th scope="col">Mean / P95 ms</th>
                  <th scope="col">Tool / LLM</th>
                </tr>
              </thead>
              <tbody>
                {metrics.map((m) => (
                  <tr key={m.config}>
                    <th scope="row" className="mono">
                      {m.config}
                    </th>
                    <td className="mono">{(m.ac_at_1 * 100).toFixed(1)}%</td>
                    <td className="mono">{(m.ac_at_3 * 100).toFixed(1)}%</td>
                    <td className="mono">
                      {m.ac_at_1_answered !== null ? `${(m.ac_at_1_answered * 100).toFixed(1)}%` : 'n/a'}
                    </td>
                    <td className="mono">{(m.completion_rate * 100).toFixed(0)}%</td>
                    <td className="mono">{(m.abstention_rate * 100).toFixed(0)}%</td>
                    <td className="mono">
                      {m.error_recovery_rate !== null ? `${(m.error_recovery_rate * 100).toFixed(0)}%` : '--'}
                    </td>
                    <td className="mono">{m.incorrect_confident_under_failure}</td>
                    <td className="mono">{m.total_retries}</td>
                    <td className="mono">
                      {m.mean_latency_ms.toFixed(0)} / {m.p95_latency_ms.toFixed(0)}
                    </td>
                    <td className="mono">
                      {m.total_tool_calls} / {m.total_llm_calls}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {manifest.demos && (
        <div className="compare-grid">
          {manifest.demos.invalid_evidence && (
            <section className="panel" aria-label="Invalid evidence rejection demo">
              <div className="panel-header">
                <h2 className="panel-title">Verification · Invalid Evidence Rejection</h2>
                <StatusBadge status={manifest.demos.invalid_evidence.status as any} />
              </div>
              <div className="panel-body" style={{ fontSize: '0.8rem' }}>
                <div>
                  Case: <span className="mono">{manifest.demos.invalid_evidence.case_id}</span> ·
                  Recovered Round:{' '}
                  <span className="mono">{manifest.demos.invalid_evidence.recovered_round}</span>
                </div>
                <ul style={{ marginBlockEnd: 0, paddingInlineStart: '1.1rem', color: 'var(--text-secondary)' }}>
                  {manifest.demos.invalid_evidence.validation_events.map((msg, i) => (
                    <li key={i}>{msg}</li>
                  ))}
                </ul>
              </div>
            </section>
          )}

          {manifest.demos.checkpoint_resume && (
            <section className="panel" aria-label="Checkpoint resume verification demo">
              <div className="panel-header">
                <h2 className="panel-title">Verification · SQLite Checkpoint Resume</h2>
                <StatusBadge status={manifest.demos.checkpoint_resume.resumed_status as any} />
              </div>
              <div className="panel-body" style={{ fontSize: '0.8rem' }}>
                <div>
                  Thread: <span className="mono">{manifest.demos.checkpoint_resume.thread_id}</span>
                </div>
                <div style={{ marginBlockStart: '0.35rem' }}>
                  Reused from SQLite:{' '}
                  <span className="mono">
                    {manifest.demos.checkpoint_resume.reused_nodes.join(', ') || 'none'}
                  </span>
                </div>
                <div style={{ marginBlockStart: '0.2rem' }}>
                  Executed on resume:{' '}
                  <span className="mono">
                    {manifest.demos.checkpoint_resume.resumed_executed_nodes.join(', ')}
                  </span>
                </div>
              </div>
            </section>
          )}
        </div>
      )}

      <div className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Per-Case Scored Breakdown ({perCaseFiltered.length} rows)</h2>
          <div style={{ display: 'flex', gap: '0.5rem' }}>
            <select
              aria-label="Filter by configuration"
              className="field-control"
              style={{ inlineSize: 'auto' }}
              value={configFilter}
              onChange={(e) => setConfigFilter(e.target.value)}
            >
              <option value="all">All Configs</option>
              {metrics.map((m) => (
                <option key={m.config} value={m.config}>
                  {m.config}
                </option>
              ))}
            </select>
            <select
              aria-label="Filter by fault type"
              className="field-control"
              style={{ inlineSize: 'auto' }}
              value={faultFilter}
              onChange={(e) => setFaultFilter(e.target.value)}
            >
              <option value="all">All Faults</option>
              {faults.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </select>
          </div>
        </div>
        <div className="panel-body">
          <div className="table-wrapper" tabIndex={0} role="region" aria-label="Per-case scored breakdown">
            <table className="data-table">
              <thead>
                <tr>
                  <th scope="col">Config</th>
                  <th scope="col">Case</th>
                  <th scope="col">Fault</th>
                  <th scope="col">True Service</th>
                  <th scope="col">Predicted Top-1</th>
                  <th scope="col">Rank</th>
                  <th scope="col">Status</th>
                  <th scope="col">Retries</th>
                  <th scope="col">Time (ms)</th>
                </tr>
              </thead>
              <tbody>
                {perCaseFiltered.map((r) => (
                  <tr key={`${r.config}-${r.case_id}`}>
                    <td className="mono">{r.config}</td>
                    <td className="mono">{r.case_id}</td>
                    <td className="mono">{r.fault}</td>
                    <td className="mono">{r.true_service}</td>
                    <td className="mono">{r.top_1 || '--'}</td>
                    <td className="mono">{r.service_rank ?? 'miss'}</td>
                    <td>
                      <StatusBadge status={r.status as any} />
                    </td>
                    <td className="mono">{r.retries}</td>
                    <td className="mono">{r.wall_time_ms}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
