import { useId, useState } from 'react';
import type { EvidenceRecord, RunSummary } from '../types';
import { StatusBadge } from './StatusBadge';

type InspectorTab = 'verdict' | 'evidence' | 'validation';

export function InspectorPanel({
  summary,
  selectedNode,
}: {
  summary: RunSummary | null;
  selectedNode: string;
}) {
  const [tab, setTab] = useState<InspectorTab>('verdict');
  const [roleFilter, setRoleFilter] = useState<string>('all');
  const baseId = useId();

  const handleTabKeyDown = (e: React.KeyboardEvent, idx: number) => {
    const order: InspectorTab[] = ['verdict', 'evidence', 'validation'];
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      setTab(order[(idx + 1) % order.length]);
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setTab(order[(idx - 1 + order.length) % order.length]);
    }
  };

  const evidenceList: EvidenceRecord[] = summary?.evidence ?? [];
  const effectiveFilter =
    roleFilter !== 'all'
      ? roleFilter
      : selectedNode === 'metrics' || selectedNode === 'logs' || selectedNode === 'traces'
        ? selectedNode
        : 'all';

  const filteredEvidence =
    effectiveFilter === 'all'
      ? evidenceList
      : evidenceList.filter((e) => e.worker_role === effectiveFilter);

  return (
    <section className="panel" aria-label="Evidence and verdict inspector">
      <div className="panel-header">
        <h2 className="panel-title">Inspector</h2>
        {summary && (
          <div style={{ display: 'flex', gap: '0.45rem', alignItems: 'center' }}>
            <span className="pill mono">{summary.case_id}</span>
            <StatusBadge status={summary.status} />
          </div>
        )}
      </div>

      <div className="tablist" role="tablist" aria-label="Inspector sections">
        {(
          [
            ['verdict', 'Judge Verdict'],
            ['evidence', `Evidence (${evidenceList.length})`],
            ['validation', 'Validation & Workers'],
          ] as const
        ).map(([key, label], idx) => (
          <button
            key={key}
            id={`${baseId}-tab-${key}`}
            type="button"
            role="tab"
            className="tab-btn"
            aria-selected={tab === key}
            onClick={() => setTab(key)}
            onKeyDown={(e) => handleTabKeyDown(e, idx)}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="panel-body scrollable-region">
        {!summary ? (
          <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: '0.82rem' }}>
            No completed run selected yet.
          </p>
        ) : (
          <>
            <div
              role="tabpanel"
              aria-labelledby={`${baseId}-tab-verdict`}
              hidden={tab !== 'verdict'}
            >
              {summary.is_fixture && (
                <div className="banner banner-warn" style={{ marginBlockEnd: '0.75rem' }}>
                  Offline deterministic fixture mode active — outputs summarize real blind
                  telemetry deterministically and are not Ollama API inferences.
                </div>
              )}

              {summary.verdict ? (
                <div style={{ display: 'grid', gap: '0.75rem' }}>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem', alignItems: 'center' }}>
                    <span className="pill mono">decision: {summary.verdict.decision}</span>
                    <span className="pill mono">round: {summary.verdict.round_num}</span>
                    <span className="pill mono">
                      confidence: {(summary.verdict.confidence * 100).toFixed(0)}%
                    </span>
                    {summary.verdict.is_degraded && (
                      <span className="pill pill-warning">Degraded Diagnosis</span>
                    )}
                  </div>

                  <div>
                    <h3 style={{ margin: '0 0 0.35rem', fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                      Ranked Root-Cause Services
                    </h3>
                    {summary.verdict.ranked_services.length === 0 ? (
                      <div style={{ color: 'var(--status-abstained)', fontSize: '0.82rem' }}>
                        Abstained / no conclusive ranking emitted.
                      </div>
                    ) : (
                      <ol style={{ margin: 0, paddingInlineStart: '1.25rem' }} className="mono">
                        {summary.verdict.ranked_services.map((svc) => (
                          <li key={svc} style={{ marginBlockEnd: '0.2rem' }}>
                            {svc}
                          </li>
                        ))}
                      </ol>
                    )}
                  </div>

                  <div>
                    <h3 style={{ margin: '0 0 0.25rem', fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                      Judge Rationale
                    </h3>
                    <p style={{ margin: 0, fontSize: '0.82rem' }}>{summary.verdict.rationale}</p>
                    {summary.verdict.verified_evidence_ids.length > 0 && (
                      <div>
                        <h3>Cited evidence</h3>
                        <p>These IDs match recorded tool outputs. Citation matching does not verify every claim in the explanation.</p>
                        <ul>{summary.verdict.verified_evidence_ids.map(id => <li key={id}><code>{id}</code></li>)}</ul>
                      </div>
                    )}
                  </div>

                  {!!summary.verdict.provisional_services?.length && (
                    <div><h3>Unconfirmed leads</h3><p>{summary.verdict.provisional_services.join(', ')}</p>
                    <p>Model-proposed leads mentioned in cited records, not accepted root causes.</p></div>
                  )}
                  {summary.verdict.abstention_reason && <p>Why it abstained: {summary.verdict.abstention_reason}</p>}
                  {summary.verdict.next_check && <p>Suggested next check (not executed): {summary.verdict.next_check}</p>}
                  {summary.verdict.unavailable_evidence.length > 0 && (
                    <div className="banner banner-error">
                      <strong>Unavailable / Rejected Evidence:</strong>
                      <ul style={{ margin: '0.3rem 0 0', paddingInlineStart: '1.1rem' }}>
                        {summary.verdict.unavailable_evidence.map((u, i) => (
                          <li key={i}>{u}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {summary.verdict.uncertainties.length > 0 && (
                    <div>
                      <h3 style={{ margin: '0 0 0.25rem', fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                        Uncertainties
                      </h3>
                      <ul style={{ margin: 0, paddingInlineStart: '1.1rem', fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                        {summary.verdict.uncertainties.map((u, i) => (
                          <li key={i}>{u}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {summary.reused_nodes.length > 0 && (
                    <div className="banner">
                      <strong>SQLite Checkpoint Resume Proof:</strong> Reused committed nodes{' '}
                      <span className="mono">{summary.reused_nodes.join(', ')}</span>; executed on
                      resume: <span className="mono">{summary.executed_nodes.join(', ')}</span>.
                    </div>
                  )}
                </div>
              ) : (
                <div className="banner banner-error">
                  {summary.error_details ?? 'Run did not reach Judge verdict.'}
                </div>
              )}
            </div>

            <div
              role="tabpanel"
              aria-labelledby={`${baseId}-tab-evidence`}
              hidden={tab !== 'evidence'}
            >
              <div style={{ display: 'flex', gap: '0.4rem', marginBlockEnd: '0.65rem', flexWrap: 'wrap' }}>
                {['all', 'metrics', 'logs', 'traces', 'baseline'].map((role) => (
                  <button
                    key={role}
                    type="button"
                    className="btn"
                    style={{
                      padding: '0.2rem 0.55rem',
                      minBlockSize: '28px',
                      borderColor:
                        effectiveFilter === role ? 'var(--accent)' : 'var(--border-subtle)',
                    }}
                    onClick={() => setRoleFilter(role)}
                  >
                    {role}
                  </button>
                ))}
              </div>
              {filteredEvidence.length === 0 ? (
                <p style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>
                  No recorded tool evidence for filter "{effectiveFilter}".
                </p>
              ) : (
                filteredEvidence.map((rec) => (
                  <details key={rec.evidence_id} className="evidence-card">
                    <summary style={{ cursor: 'pointer', fontSize: '0.8rem' }}>
                      <span className="mono" style={{ color: 'var(--accent)' }}>
                        {rec.evidence_id}
                      </span>{' '}
                      · <strong>{rec.tool_name}</strong>{' '}
                      <span className="mono" style={{ color: 'var(--text-muted)' }}>
                        ({rec.duration_ms}ms)
                      </span>
                    </summary>
                    <div style={{ marginBlockStart: '0.45rem', fontSize: '0.76rem', color: 'var(--text-secondary)' }}>
                      Args: <span className="mono">{JSON.stringify(rec.args)}</span>
                    </div>
                    {Object.keys(rec.numeric_facts).length > 0 && (
                      <div style={{ marginBlockStart: '0.35rem', fontSize: '0.75rem' }}>
                        <span style={{ color: 'var(--text-muted)' }}>Deterministic facts: </span>
                        <span className="mono">
                          {Object.entries(rec.numeric_facts)
                            .slice(0, 6)
                            .map(([k, v]) => `${k}=${v}`)
                            .join(', ')}
                        </span>
                      </div>
                    )}
                    <pre className="evidence-pre">{JSON.stringify(rec.result, null, 2)}</pre>
                  </details>
                ))
              )}
            </div>

            <div
              role="tabpanel"
              aria-labelledby={`${baseId}-tab-validation`}
              hidden={tab !== 'validation'}
            >
              {summary.validation && (
                <div style={{ marginBlockEnd: '0.85rem' }}>
                  <h3 style={{ margin: '0 0 0.4rem', fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                    Deterministic Numeric Verification
                  </h3>
                  {summary.validation.numeric_checks.length === 0 ? (
                    <p style={{ fontSize: '0.79rem', color: 'var(--text-muted)' }}>
                      No numeric claims checked.
                    </p>
                  ) : (
                    <div className="table-wrapper" tabIndex={0} role="region" aria-label="Numeric check results">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th scope="col">Worker</th>
                            <th scope="col">Fact Key</th>
                            <th scope="col">Claimed</th>
                            <th scope="col">Actual</th>
                            <th scope="col">Status</th>
                          </tr>
                        </thead>
                        <tbody>
                          {summary.validation.numeric_checks.map((chk, i) => (
                            <tr key={i}>
                              <td className="mono">{chk.worker_role}</td>
                              <td className="mono">{chk.fact_key}</td>
                              <td className="mono">{chk.claimed_value}</td>
                              <td className="mono">{chk.actual_value ?? 'missing'}</td>
                              <td>
                                <StatusBadge status={chk.passed ? 'succeeded' : 'rejected'} />
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}

              <h3 style={{ margin: '0 0 0.4rem', fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                Worker Reports ({summary.worker_reports.length})
              </h3>
              {summary.worker_reports.map((rep, idx) => (
                <div key={`${rep.role}-${rep.round_num}-${idx}`} className="evidence-card">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBlockEnd: '0.35rem' }}>
                    <span className="mono" style={{ fontWeight: 600 }}>
                      {rep.role} (r{rep.round_num}·a{rep.attempt})
                    </span>
                    <StatusBadge status={rep.status} />
                  </div>
                  {rep.summary && <div style={{ fontSize: '0.8rem' }}>{rep.summary}</div>}
                  {rep.candidate_services.length > 0 && (
                    <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)', marginBlockStart: '0.25rem' }}>
                      Candidates: <span className="mono">{rep.candidate_services.join(', ')}</span>
                    </div>
                  )}
                  {rep.error_details && (
                    <div style={{ fontSize: '0.76rem', color: 'var(--status-failed)', marginBlockStart: '0.25rem' }}>
                      {rep.error_details}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </>
        )}
      </div>
    </section>
  );
}
