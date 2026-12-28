export type NodeStatus =
  | 'queued'
  | 'running'
  | 'retrying'
  | 'succeeded'
  | 'failed'
  | 'degraded'
  | 'interrupted'
  | 'abstained'
  | 'rejected';

export type FailureMode =
  | 'none'
  | 'transient_error'
  | 'timeout'
  | 'permanent_failure'
  | 'invalid_output'
  | 'interruption';

export type InvalidOutputVariant =
  | 'malformed_schema'
  | 'nonexistent_evidence_id'
  | 'altered_numeric';

export type NodeTarget = 'planner' | 'metrics' | 'logs' | 'traces' | 'judge';

export interface FailureInjectionConfig {
  target_node: NodeTarget | null;
  mode: FailureMode;
  invalid_variant: InvalidOutputVariant;
  timeout_delay_s: number;
  worker_timeout_s: number | null;
  recovery_enabled: boolean;
  max_attempts: number;
  fail_attempts: number | null;
  clear_on_resume: boolean;
}

export interface BlindCaseSummary {
  case_id: string;
  dataset: string;
  system: string;
  inject_time: number;
  window_start: number;
  window_end: number;
  available_modalities: string[];
  candidate_services: string[];
  n_candidate_metrics: number;
}

export interface CohortMetadata {
  dataset: string;
  dataset_revision: string;
  full_dataset_n_cases: number;
  fault_types: string[];
  scored_case_ids: string[];
  dev_case_ids: string[];
  scored_distribution: Record<string, number>;
  frozen: boolean;
}

export interface HealthInfo {
  status: string;
  default_provider: 'fixture' | 'ollama';
  ollama_configured: boolean;
  ollama_model: string;
  dataset: {
    ready: boolean;
    n_cases: number;
    systems?: string[];
    modality_counts?: Record<string, number>;
  };
  budgets: {
    worker_timeout_s: number;
    max_attempts: number;
    max_reinvestigations: number;
    recursion_limit: number;
    max_tool_calls_per_run: number;
    max_llm_calls_per_run: number;
  };
}

export interface UsageStats {
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  llm_calls: number;
  tool_calls: number;
  estimated_cost_usd: number | null;
  is_fixture: boolean;
  model_id: string;
}

export interface EvidenceRecord {
  evidence_id: string;
  worker_role: string;
  round_num: number;
  attempt: number;
  tool_name: string;
  args: Record<string, unknown>;
  ok: boolean;
  error: string | null;
  duration_ms: number;
  result: Record<string, unknown>;
  numeric_facts: Record<string, number>;
  referenced_services: string[];
  timestamp: string;
}

export interface EvidenceObservation {
  evidence_id: string;
  statement: string;
  services: string[];
  numeric_claim: {
    evidence_id: string;
    fact_key: string;
    claimed_value: number;
    service: string;
  } | null;
}

export interface WorkerReport {
  role: 'metrics' | 'logs' | 'traces';
  round_num: number;
  status: NodeStatus;
  attempt: number;
  started_at: string;
  finished_at: string;
  duration_ms: number;
  candidate_services: string[];
  evidence_ids: string[];
  observations: EvidenceObservation[];
  uncertainties: string[];
  error_details: string | null;
  validation_errors: string[];
  validation_passed: boolean;
  summary: string;
  usage: UsageStats;
}

export interface ValidationReport {
  round_num: number;
  valid_workers: string[];
  rejected_workers: Record<string, string[]>;
  failed_workers: Record<string, string>;
  missing_modalities: string[];
  validated_evidence_ids: string[];
  numeric_checks: Array<{
    worker_role: string;
    evidence_id: string;
    fact_key: string;
    claimed_value: number;
    actual_value: number | null;
    passed: boolean;
    reason: string;
  }>;
  candidate_vocabulary_ok: boolean;
  evidence_based_candidates: string[];
  conflicting_hypotheses: boolean;
  summary_notes: string[];
}

export interface JudgeVerdict {
  provisional_services?: string[];
  abstention_reason?: string;
  next_check?: string;
  decision: 'accept' | 'reinvestigate' | 'degraded' | 'abstain' | 'failed';
  round_num: number;
  attempt: number;
  ranked_services: string[];
  cited_evidence_ids: string[];
  verified_evidence_ids: string[];
  unverified_claims: string[];
  unavailable_evidence: string[];
  uncertainties: string[];
  reinvestigate_targets: string[];
  reinvestigate_focus: string;
  rationale: string;
  confidence: number;
  is_degraded: boolean;
  is_abstained: boolean;
  error_details: string | null;
  usage: UsageStats;
}

export interface RunEvent {
  seq: number;
  run_id: string;
  thread_id: string;
  timestamp: string;
  monotonic_ms: number;
  node: string;
  event_type: string;
  attempt: number;
  round_num: number;
  status: NodeStatus | null;
  message: string;
  details: Record<string, unknown>;
}

export interface RunSummary {
  run_id: string;
  thread_id: string;
  case_id: string;
  system: string;
  architecture: 'multi_agent' | 'single_agent';
  provider: string;
  model_id: string;
  is_fixture: boolean;
  status: NodeStatus;
  failure_injection: FailureInjectionConfig;
  started_at: string;
  finished_at: string | null;
  wall_time_ms: number;
  executed_nodes: string[];
  reused_nodes: string[];
  node_statuses: Record<string, NodeStatus>;
  planner: {
    status: NodeStatus;
    attempt: number;
    duration_ms: number;
    error_details: string | null;
    plan: {
      incident_summary: string;
      available_modalities: string[];
      uncertainties: string[];
    } | null;
  } | null;
  worker_reports: WorkerReport[];
  validation: ValidationReport | null;
  verdict: JudgeVerdict | null;
  evidence: EvidenceRecord[];
  events: RunEvent[];
  usage: UsageStats;
  checkpoint_available: boolean;
  error_details: string | null;
}

export interface EvalMetricRow {
  config: string;
  is_fixture: boolean;
  is_subset_benchmark: boolean;
  n_cases: number;
  n_answered: number;
  n_completed: number;
  n_abstained: number;
  n_failed: number;
  n_degraded: number;
  ac_at_1: number;
  ac_at_3: number;
  ac_at_5: number;
  avg_at_5: number;
  ac_at_1_answered: number | null;
  ac_at_3_answered: number | null;
  completion_rate: number;
  abstention_rate: number;
  failure_rate: number;
  error_recovery_rate: number | null;
  incorrect_confident_under_failure: number;
  evidence_validation_failures: number;
  mean_latency_ms: number;
  p95_latency_ms: number;
  per_worker_mean_latency_ms: Record<string, number | null>;
  total_retries: number;
  mean_retries: number;
  total_input_tokens: number;
  total_output_tokens: number;
  total_tokens: number;
  total_tool_calls: number;
  total_llm_calls: number;
  total_estimated_cost_usd: number | null;
}

export interface EvalResultsResponse {
  available: boolean;
  source_path?: string;
  cohort: CohortMetadata | null;
  manifest?: {
    generated_at: string;
    benchmark_mode: string;
    is_fixture: boolean;
    provider: string;
    model_id: string;
    dataset: string;
    dataset_revision: string;
    full_dataset_n_cases: number;
    scored_case_ids: string[];
    dev_case_ids: string[];
    demos?: {
      invalid_evidence?: {
        case_id: string;
        run_id: string;
        status: string;
        validation_events: string[];
        recovered_round: number | null;
      };
      checkpoint_resume?: {
        case_id: string;
        run_id: string;
        thread_id: string;
        interrupted_status: string;
        resumed_status: string;
        reused_nodes: string[];
        resumed_executed_nodes: string[];
      };
    };
  };
  metrics?: EvalMetricRow[];
  per_case?: Array<{
    config: string;
    case_id: string;
    fault: string;
    true_service: string;
    status: string;
    decision: string;
    top_1: string;
    top_3: string;
    service_rank: number | null;
    hit_at_1: boolean;
    hit_at_3: boolean;
    abstained: boolean;
    degraded: boolean;
    retries: number;
    validation_failures: number;
    wall_time_ms: number;
    tool_calls: number;
    llm_calls: number;
  }>;
}
