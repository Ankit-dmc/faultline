import { useCallback, useEffect, useId, useRef, useState } from 'react';
import {
  getCases,
  getEvalResults,
  getHealth,
  getRun,
  listRuns,
  resumeRun,
  startRun,
  subscribeRunEvents,
} from './api';
import { ComparisonView } from './components/ComparisonView';
import { ControlPanel } from './components/ControlPanel';
import { EvaluationView } from './components/EvaluationView';
import { ExecutionGraph } from './components/ExecutionGraph';
import { InspectorPanel } from './components/InspectorPanel';
import { StatusBadge } from './components/StatusBadge';
import { TimelinePanel } from './components/TimelinePanel';
import {
  applyRunEvent,
  createInitialLiveView,
  hydrateFromRunSummary,
  type LiveRunView,
} from './state/runReducer';
import type {
  BlindCaseSummary,
  CohortMetadata,
  EvalResultsResponse,
  FailureInjectionConfig,
  HealthInfo,
  RunSummary,
} from './types';

type MainTab = 'investigate' | 'compare' | 'evaluate';

export function App() {
  const [activeTab, setActiveTab] = useState<MainTab>('investigate');
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [cases, setCases] = useState<BlindCaseSummary[]>([]);
  const [cohort, setCohort] = useState<CohortMetadata | null>(null);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [evalData, setEvalData] = useState<EvalResultsResponse | null>(null);

  const [selectedCaseId, setSelectedCaseId] = useState<string>('');
  const [provider, setProvider] = useState<'fixture' | 'gemini'>('fixture');
  const [architecture, setArchitecture] = useState<'multi_agent' | 'single_agent'>('multi_agent');
  const [failure, setFailure] = useState<FailureInjectionConfig>({
    target_node: null,
    mode: 'none',
    invalid_variant: 'nonexistent_evidence_id',
    timeout_delay_s: 2.0,
    worker_timeout_s: 1.0,
    recovery_enabled: true,
    max_attempts: 3,
    fail_attempts: null,
    clear_on_resume: true,
  });
  const [pauseBeforeJudge, setPauseBeforeJudge] = useState<boolean>(false);

  const [live, setLive] = useState<LiveRunView>(() => createInitialLiveView());
  const [selectedNode, setSelectedNode] = useState<string>('judge');
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [elapsedMs, setElapsedMs] = useState<number>(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const unsubRef = useRef<(() => void) | null>(null);
  const runStartPerfRef = useRef<number>(0);
  const tabBaseId = useId();

  const refreshMetadata = useCallback(async () => {
    try {
      const [h, c, r, ev] = await Promise.all([
        getHealth(),
        getCases().catch(() => ({ cases: [], cohort: null })),
        listRuns(40).catch(() => ({ runs: [] })),
        getEvalResults().catch(() => null),
      ]);
      setHealth(h);
      if (h.default_provider === 'gemini' && h.gemini_configured) {
        setProvider('gemini');
      }
      setCases(c.cases);
      setCohort(c.cohort);
      setRuns(r.runs);
      setEvalData(ev);
      if (c.cases.length > 0 && !selectedCaseId) {
        setSelectedCaseId(c.cohort?.dev_case_ids?.[0] ?? c.cases[0].case_id);
      }
      if (r.runs.length > 0 && !live.runId) {
        setLive(hydrateFromRunSummary(r.runs[0]));
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to connect to FaultLine backend.');
    }
  }, [selectedCaseId, live.runId]);

  useEffect(() => {
    void refreshMetadata();
    return () => {
      unsubRef.current?.();
    };
  }, [refreshMetadata]);

  useEffect(() => {
    if (!isRunning) return;
    const handle = window.setInterval(() => {
      setElapsedMs(Math.round(performance.now() - runStartPerfRef.current));
    }, 80);
    return () => window.clearInterval(handle);
  }, [isRunning]);

  const attachStream = useCallback((runId: string) => {
    unsubRef.current?.();
    setIsRunning(true);
    runStartPerfRef.current = performance.now();

    unsubRef.current = subscribeRunEvents(
      runId,
      (ev) => {
        setLive((prev) => applyRunEvent(prev, ev));
      },
      async () => {
        try {
          const finalRun = await getRun(runId);
          setLive(hydrateFromRunSummary(finalRun));
          setElapsedMs(finalRun.wall_time_ms);
          const { runs: updated } = await listRuns(40);
          setRuns(updated);
        } catch (err) {
          setErrorMsg(err instanceof Error ? err.message : 'Failed loading completed run.');
        } finally {
          setIsRunning(false);
        }
      },
      (err) => {
        setErrorMsg(err instanceof Error ? err.message : 'SSE connection error');
        setIsRunning(false);
      },
    );
  }, []);

  const handleRun = async () => {
    setErrorMsg(null);
    setLive(createInitialLiveView());
    setElapsedMs(0);
    try {
      const resp = await startRun({
        case_id: selectedCaseId,
        provider,
        architecture,
        failure_injection: failure,
        interrupt_before: pauseBeforeJudge ? ['judge'] : [],
      });
      attachStream(resp.run_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to start investigation');
    }
  };

  const handleResume = async () => {
    if (!live.runId) return;
    setErrorMsg(null);
    try {
      const resp = await resumeRun(live.runId, true);
      attachStream(resp.run_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to resume checkpoint');
    }
  };

  const handleRunComparisonPair = async () => {
    setErrorMsg(null);
    setIsRunning(true);
    try {
      const healthyResp = await startRun({
        case_id: selectedCaseId,
        provider,
        architecture: 'multi_agent',
        failure_injection: {
          ...failure,
          target_node: null,
          mode: 'none',
        },
      });
      // Wait for healthy run to settle, then trigger injected-failure run and stream it
      for (let i = 0; i < 60; i++) {
        await new Promise((r) => setTimeout(r, 250));
        const cur = await getRun(healthyResp.run_id);
        if (cur.status !== 'running' && cur.status !== 'queued') break;
      }
      setLive(createInitialLiveView());
      const faultyResp = await startRun({
        case_id: selectedCaseId,
        provider,
        architecture: 'multi_agent',
        failure_injection: failure,
      });
      attachStream(faultyResp.run_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Comparison pair failed');
      setIsRunning(false);
    }
  };

  const canResume = Boolean(
    live.summary?.checkpoint_available && live.summary?.status === 'interrupted',
  );

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand-block">
          <h1 className="brand-title">FaultLine</h1>
          <span className="brand-subtitle">
            Failure-Aware Multi-Agent Microservice RCA
          </span>
        </div>

        <nav className="header-nav" aria-label="Workspace views">
          <div role="tablist" aria-label="Primary workspace tabs" style={{ display: 'flex', gap: '0.25rem' }}>
            {(
              [
                ['investigate', 'Live Investigation'],
                ['compare', `Comparison (${runs.length})`],
                ['evaluate', 'Evaluation'],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                id={`${tabBaseId}-${key}`}
                type="button"
                role="tab"
                className="nav-tab"
                aria-selected={activeTab === key}
                onClick={() => setActiveTab(key)}
              >
                {label}
              </button>
            ))}
          </div>
        </nav>

        <div className="header-meta">
          <span className={`pill ${provider === 'fixture' ? 'pill-warning' : 'pill-live'}`}>
            {provider === 'fixture'
              ? 'FIXTURE PROVIDER (NO GEMINI)'
              : `GEMINI LIVE: ${health?.gemini_model ?? 'gemini-2.5-flash'}`}
          </span>
          <span className="pill mono">
            {health?.dataset.ready
              ? `RE2-OB: ${health.dataset.n_cases} blind cases`
              : 'Dataset unavailable'}
          </span>
        </div>
      </header>

      <main className="main-workspace">
        {errorMsg && (
          <div className="banner banner-error" role="alert">
            {errorMsg}
          </div>
        )}

        {activeTab === 'investigate' && (
          <div className="investigate-grid">
            <ControlPanel
              cases={cases}
              cohort={cohort}
              health={health}
              selectedCaseId={selectedCaseId}
              onSelectCaseId={setSelectedCaseId}
              provider={provider}
              onProviderChange={setProvider}
              architecture={architecture}
              onArchitectureChange={setArchitecture}
              failure={failure}
              onFailureChange={setFailure}
              pauseBeforeJudge={pauseBeforeJudge}
              onPauseBeforeJudgeChange={setPauseBeforeJudge}
              isRunning={isRunning}
              canResume={canResume}
              onRun={handleRun}
              onRunComparisonPair={handleRunComparisonPair}
              onResume={handleResume}
            />

            <div className="center-stack">
              <section className="panel" aria-label="Execution graph panel">
                <div className="panel-header">
                  <h2 className="panel-title">LangGraph Execution Topology</h2>
                  <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
                    {live.runId && <span className="pill mono">{live.runId}</span>}
                    <span className="pill mono">
                      {isRunning
                        ? `${elapsedMs} ms`
                        : live.summary
                          ? `${live.summary.wall_time_ms} ms`
                          : '0 ms'}
                    </span>
                    <StatusBadge status={live.runStatus} />
                  </div>
                </div>
                <ExecutionGraph
                  live={live}
                  selectedNode={selectedNode}
                  onSelectNode={setSelectedNode}
                />
              </section>

              <div className="lower-split">
                <InspectorPanel summary={live.summary} selectedNode={selectedNode} />
                <TimelinePanel events={live.events} />
              </div>
            </div>
          </div>
        )}

        {activeTab === 'compare' && <ComparisonView runs={runs} />}
        {activeTab === 'evaluate' && <EvaluationView evalData={evalData} />}
      </main>
    </div>
  );
}

export default App;
