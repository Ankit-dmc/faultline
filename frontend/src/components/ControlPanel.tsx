import type {
  BlindCaseSummary,
  CohortMetadata,
  FailureInjectionConfig,
  FailureMode,
  HealthInfo,
  InvalidOutputVariant,
  NodeTarget,
} from '../types';

interface Props {
  cases: BlindCaseSummary[];
  cohort: CohortMetadata | null;
  health: HealthInfo | null;
  selectedCaseId: string;
  onSelectCaseId: (id: string) => void;
  provider: 'fixture' | 'ollama';
  onProviderChange: (p: 'fixture' | 'ollama') => void;
  architecture: 'multi_agent' | 'single_agent';
  onArchitectureChange: (a: 'multi_agent' | 'single_agent') => void;
  failure: FailureInjectionConfig;
  onFailureChange: (cfg: FailureInjectionConfig) => void;
  pauseBeforeJudge: boolean;
  onPauseBeforeJudgeChange: (v: boolean) => void;
  isRunning: boolean;
  canResume: boolean;
  onRun: () => void;
  onRunComparisonPair: () => void;
  onResume: () => void;
}

export function ControlPanel({
  cases,
  cohort,
  health,
  selectedCaseId,
  onSelectCaseId,
  provider,
  onProviderChange,
  architecture,
  onArchitectureChange,
  failure,
  onFailureChange,
  pauseBeforeJudge,
  onPauseBeforeJudgeChange,
  isRunning,
  canResume,
  onRun,
  onRunComparisonPair,
  onResume,
}: Props) {
  const scoredSet = new Set(cohort?.scored_case_ids ?? []);
  const devSet = new Set(cohort?.dev_case_ids ?? []);
  const selectedCase = cases.find((c) => c.case_id === selectedCaseId);
  const ollamaReady = Boolean(health?.ollama_configured);

  const updateFailure = (patch: Partial<FailureInjectionConfig>) => {
    const next = { ...failure, ...patch };
    if (next.mode === 'none') {
      next.target_node = null;
    } else if (!next.target_node) {
      next.target_node = 'metrics';
    }
    onFailureChange(next);
  };

  return (
    <aside className="panel" aria-label="Investigation controls">
      <div className="panel-header">
        <h2 className="panel-title">Incident &amp; Fault Controls</h2>
      </div>
      <div className="panel-body">
        <div className="control-group">
          <label className="control-label" htmlFor="incident-select">
            Blind Incident Case (RE2-OB)
          </label>
          <select
            id="incident-select"
            className="field-control mono"
            value={selectedCaseId}
            onChange={(e) => onSelectCaseId(e.target.value)}
          >
            {cases.map((c) => {
              const tag = scoredSet.has(c.case_id)
                ? ' [Cohort-12]'
                : devSet.has(c.case_id)
                  ? ' [Dev]'
                  : '';
              return (
                <option key={c.case_id} value={c.case_id}>
                  {c.case_id}
                  {tag}
                </option>
              );
            })}
          </select>
          {selectedCase && (
            <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
              {selectedCase.system} · {selectedCase.candidate_services.length} services ·{' '}
              {selectedCase.n_candidate_metrics} metrics · {selectedCase.available_modalities.length}{' '}
              streams
            </div>
          )}
        </div>

        <div className="control-group">
          <label className="control-label" htmlFor="provider-select">
            Model Provider
          </label>
          <select
            id="provider-select"
            className="field-control"
            value={provider}
            onChange={(e) => onProviderChange(e.target.value as 'fixture' | 'ollama')}
          >
            <option value="fixture">Offline Deterministic Fixture (No API Key)</option>
            <option value="ollama" disabled={!ollamaReady}>
              Optional local AI ({health?.ollama_model ?? 'qwen2.5:1.5b'})
              {!ollamaReady ? ' — local service unavailable' : ''}
            </option>
          </select>
        </div>

        <div className="control-group">
          <label className="control-label" htmlFor="arch-select">
            Execution Architecture
          </label>
          <select
            id="arch-select"
            className="field-control"
            value={architecture}
            onChange={(e) =>
              onArchitectureChange(e.target.value as 'multi_agent' | 'single_agent')
            }
          >
            <option value="multi_agent" disabled={provider === 'ollama'}>5-Agent LangGraph (Parallel Fan-Out)</option>
            <option value="single_agent">Single-Agent Baseline (All Modalities)</option>
          </select>
        </div>

        <hr style={{ border: 0, borderTop: '1px solid var(--border-subtle)', marginBlock: '0.8rem' }} />

        <div className="control-group">
          <label className="control-label" htmlFor="failure-mode-select">
            Runtime Failure Injection
          </label>
          <select
            id="failure-mode-select"
            className="field-control"
            disabled={architecture === 'single_agent'}
            value={failure.mode}
            onChange={(e) => updateFailure({ mode: e.target.value as FailureMode })}
          >
            <option value="none">None (Healthy Run)</option>
            <option value="transient_error">A · Transient Error (1st Attempt)</option>
            <option value="timeout">B · Deadline Timeout + Late Guard</option>
            <option value="permanent_failure">C · Permanent Worker Failure</option>
            <option value="invalid_output">D · Invalid / Fabricated Evidence</option>
            <option value="interruption">E · Mid-Flight Crash / Resume</option>
          </select>
        </div>

        {failure.mode !== 'none' && architecture === 'multi_agent' && (
          <>
            <div className="control-group">
              <label className="control-label" htmlFor="target-node-select">
                Target Agent Boundary
              </label>
              <select
                id="target-node-select"
                className="field-control"
                value={failure.target_node ?? 'metrics'}
                onChange={(e) => updateFailure({ target_node: e.target.value as NodeTarget })}
              >
                <option value="metrics">Metrics Agent</option>
                <option value="logs">Logs Agent</option>
                <option value="traces">Traces Agent</option>
                <option value="planner">Planner</option>
                <option value="judge">Judge</option>
              </select>
            </div>

            {failure.mode === 'invalid_output' && (
              <div className="control-group">
                <label className="control-label" htmlFor="invalid-variant-select">
                  Corruption Variant
                </label>
                <select
                  id="invalid-variant-select"
                  className="field-control"
                  value={failure.invalid_variant}
                  onChange={(e) =>
                    updateFailure({
                      invalid_variant: e.target.value as InvalidOutputVariant,
                    })
                  }
                >
                  <option value="nonexistent_evidence_id">Nonexistent evidence_id</option>
                  <option value="altered_numeric">Altered tool numeric value</option>
                  <option value="malformed_schema">Out-of-vocab / empty schema</option>
                </select>
              </div>
            )}

            <div className="field-row control-group">
              <div>
                <label className="control-label" htmlFor="max-attempts-input">
                  Max Attempts
                </label>
                <input
                  id="max-attempts-input"
                  type="number"
                  min={1}
                  max={5}
                  className="field-control mono"
                  value={failure.max_attempts}
                  onChange={(e) =>
                    updateFailure({ max_attempts: Math.max(1, Number(e.target.value) || 1) })
                  }
                />
              </div>
              <div>
                <label className="control-label" htmlFor="timeout-input">
                  Timeout (s)
                </label>
                <input
                  id="timeout-input"
                  type="number"
                  step={0.1}
                  min={0.1}
                  max={30}
                  className="field-control mono"
                  value={failure.worker_timeout_s ?? 1.2}
                  onChange={(e) => {
                    const wt = Math.max(0.1, Number(e.target.value) || 1.0);
                    updateFailure({ worker_timeout_s: wt, timeout_delay_s: wt + 1.0 });
                  }}
                />
              </div>
            </div>

            <div className="control-group">
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={failure.recovery_enabled}
                  onChange={(e) => updateFailure({ recovery_enabled: e.target.checked })}
                />
                <span>Recovery enabled (retry, error handler, reinvestigate)</span>
              </label>
            </div>
          </>
        )}

        {architecture === 'multi_agent' && (
          <div className="control-group">
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={pauseBeforeJudge}
                onChange={(e) => onPauseBeforeJudgeChange(e.target.checked)}
              />
              <span>Checkpoint pause before Judge</span>
            </label>
          </div>
        )}

        <div className="btn-stack">
          <button
            type="button"
            className="btn btn-primary"
            disabled={isRunning || !selectedCaseId}
            onClick={onRun}
          >
            {isRunning ? 'Running Investigation...' : 'Run Investigation'}
          </button>

          {canResume && (
            <button
              type="button"
              className="btn btn-resume"
              disabled={isRunning}
              onClick={onResume}
            >
              Resume from SQLite Checkpoint
            </button>
          )}

          {architecture === 'multi_agent' && failure.mode !== 'none' && (
            <button
              type="button"
              className="btn"
              disabled={isRunning || !selectedCaseId}
              onClick={onRunComparisonPair}
            >
              Run Healthy + Fault Pair
            </button>
          )}
        </div>
      </div>
    </aside>
  );
}
