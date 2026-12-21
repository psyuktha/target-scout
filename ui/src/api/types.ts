// Types for the API contract (BUILD_SPEC.md, "API contract"). Kept by hand to match
// agent4target/api.py and agent4target/schemas.py.
//
// `literature_evidence.n_papers_analyzed` is deliberately absent: it is 0 even when papers
// were analysed (see "Known issues" in BUILD_SPEC.md) and must not be displayed.

export type Tier = 'HIGH' | 'MEDIUM' | 'LOW'
export type DataMode = 'live' | 'fixtures'

export interface LlmStatus {
  enabled: boolean
  provider: string
  model: string | null
}

export interface Health {
  mode: DataMode
  llm: LlmStatus | null
  mlflow_ui_url: string | null
  /** Set when tracing is on; with mlflow_ui_url it makes the trace link. */
  mlflow_experiment_id?: string | null
}

export type StepName = 'resolve' | 'plan' | 'collect' | 'score' | 'reflect' | 'explain'
export type SourceName = 'open_targets' | 'pharos' | 'depmap' | 'pubmed'
export type SourceStatus = 'ok' | 'failed' | 'skipped'

// Evidence (UTC timestamps end in Z)
interface EvidenceBase {
  score: number
  retrieved_at: string
  metadata: Record<string, unknown>
}
export interface GeneticEvidence extends EvidenceBase {
  top_disease_name: string
  top_disease_score: number
  n_diseases: number
}
export interface DruggabilityEvidence extends EvidenceBase {
  development_level: string
  n_drugs: number
  n_ligands: number
}
export interface DependencyEvidence extends EvidenceBase {
  n_dependent_lines: number
  n_total_lines: number
  dependency_fraction: number
  is_common_essential: boolean
}
export interface LiteratureEvidence extends EvidenceBase {
  n_publications: number
}

export interface Explanation {
  overall_assessment: string
  confidence_level: string
  score_rationale: Record<string, string>
  supporting_evidence: string[]
  caveats: string[]
  diseases_summary: string | null
}

export interface EvidenceBundle {
  target_symbol: string
  target_ensembl_id: string | null
  genetic_evidence: GeneticEvidence | null
  druggability_evidence: DruggabilityEvidence | null
  dependency_evidence: DependencyEvidence | null
  literature_evidence: LiteratureEvidence | null
  aggregate_score: number | null
  explanation: Explanation | null
  status: string
  errors: string[]
  created_at: string
  completed_at: string | null
  metadata: Record<string, unknown>
}

// SSE events from GET /api/analyze/stream
export interface PlanData { sources: SourceName[]; reason: string }
export interface SourceResultData {
  source: SourceName
  status: SourceStatus
  duration_ms: number
  message: string
}
export interface ReflectData { action: 'accept' | 'retry'; reason: string; sources: SourceName[] }
export interface ResultData { bundle: EvidenceBundle; tier: Tier; trace_id: string | null }
export interface ErrorData { code: string; message: string }

export type StreamEvent =
  | { type: 'run_start'; data: { gene: string; use_llm: boolean } }
  | { type: 'step_start'; data: { step: StepName; round: number } }
  | { type: 'plan'; data: PlanData }
  | { type: 'source_result'; data: SourceResultData }
  | { type: 'reflect'; data: ReflectData }
  | { type: 'step_end'; data: { step: StepName; duration_ms: number; summary: string } }
  | { type: 'result'; data: ResultData }
  | { type: 'error'; data: ErrorData }

export const STREAM_EVENT_NAMES = [
  'run_start', 'step_start', 'plan', 'source_result', 'reflect', 'step_end', 'result', 'error',
] as const

// GET /api/results, POST /api/compare
export interface ResultListItem {
  gene: string
  aggregate_score: number | null
  tier: Tier
  created_at: string
}

export interface GeneSummary {
  gene: string
  tier: Tier | null
  aggregate_score: number | null
  genetic_score: number | null
  druggability_score: number | null
  dependency_score: number | null
  literature_score: number | null
  errors: string[]
}

// GET /api/evals/latest
export type ScorerName =
  | 'tier_match' | 'score_in_range' | 'sources_sufficient' | 'no_hallucinated_numbers'

export interface EvalCase {
  gene: string
  expected_tier: Tier | null
  expected_error: string | null
  predicted_tier: Tier | null
  predicted_error: string | null
  score: number | null
  expected_min: number | null
  expected_max: number | null
  scorers: Partial<Record<ScorerName, boolean>>
  passed: boolean | null
  ungrounded_numbers: string[]
  latency_ms: number
  error: string | null
  skipped: boolean
  skip_reason?: string
}

export interface EvalSummary {
  n_cases: number
  n_skipped: number
  n_passed: number
  pass_rate: number
  threshold: number
  tier_accuracy: number
  score_in_range_rate: number
  sources_sufficient_rate: number
  grounded_rate: number
  avg_latency_ms: number
}

export interface EvalReport {
  run_id: string
  created_at: string
  mode: 'offline' | 'live'
  summary: EvalSummary
  cases: EvalCase[]
  mlflow_url: string | null
}
