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
  const [provider, setProvider] = useState<'fixture' | 'ollama'>('fixture');
  const [architecture, setArchitecture] = useState<'multi_agent' | 'single_agent'>('multi_agent');
  const [failure, setFailure] = useState<FailureInjectionConfig>({
    target_node: null,
    mode: 'none',
    invalid_variant: 'nonexistent_evidence_id',
    timeout_delay_s: 2.0,
    worker_timeout_s: null,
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

  const providerInitialized = useRef(false);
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
      if (!providerInitialized.current) {
        providerInitialized.current = true;
        if (h.default_provider === 'ollama' && h.ollama_configured) {
          setProvider('ollama');
          setArchitecture('single_agent');
        }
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
  }, []);

  useEffect(() => () => unsubRef.current?.(), []);

  useEffect(() => {
    if (!isRunning) return;
    const handle = window.setInterval(() => {
      setElapsedMs(Math.round(performance.now() - runStartPerfRef.current));
    }, 80);
    return () => window.clearInterval(handle);
  }, [isRunning]);

  const attachStream = useCallback((runId: string, after = 0) => {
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
          let finalRun = await getRun(runId);
          for (let i = 0; i < 40 && ['running', 'queued'].includes(finalRun.status); i++) {
            await new Promise(resolve => setTimeout(resolve, 100));
            finalRun = await getRun(runId);
          }
          if (['running', 'queued'].includes(finalRun.status)) {
            throw new Error('Run summary is still being saved. Reload to check run history.');
          }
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
      after,
    );
  }, []);

  const handleRun = async () => {
    setErrorMsg(null);
    const pending = createInitialLiveView();
    pending.runStatus = 'running';
    if (architecture === 'single_agent') pending.nodes.baseline.status = 'running';
    setLive(pending);
    setElapsedMs(0);
    setIsRunning(true);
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
      setIsRunning(false);
      setErrorMsg(err instanceof Error ? err.message : 'Failed to start investigation');
    }
  };

  const handleResume = async () => {
    if (!live.runId) return;
    setErrorMsg(null);
    try {
      const resp = await resumeRun(live.runId, true);
      attachStream(resp.run_id, Math.max(0, ...live.events.map(e => e.seq)));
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
          worker_timeout_s: null,
        },
      });
      // Wait for healthy run to settle, then trigger injected-failure run and stream it
      for (let i = 0; i < 1200; i++) {
        await new Promise((r) => setTimeout(r, 250));
        const cur = await getRun(healthyResp.run_id);
        if (cur.status !== 'running' && cur.status !== 'queued') break;
        if (i === 1199) throw new Error('Healthy run is still running. Check run history before retrying.');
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
              ? 'FIXTURE DEMO (NO MODEL)'
              : `LOCAL AI: ${health?.ollama_model ?? 'qwen2.5:1.5b'}`}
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
              onProviderChange={(next) => {
                setProvider(next);
                if (next === 'ollama') {
                  setArchitecture('single_agent');
                  setPauseBeforeJudge(false);
                }
              }}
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
                  architecture={architecture}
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
