import type { EvidenceBundle, Health, SourceName, Tier } from '../api/types'

export const EXAMPLE_GENES = ['BRCA1', 'EGFR', 'KRAS', 'TP53'] as const

export const SOURCE_NAMES: SourceName[] = ['open_targets', 'pharos', 'depmap', 'pubmed']

export const SOURCE_LABEL: Record<SourceName, string> = {
  open_targets: 'Open Targets',
  pharos: 'PHAROS',
  depmap: 'DepMap',
  pubmed: 'PubMed',
}

/** What each source measures, for the score bars. */
export const SOURCE_KIND: Record<SourceName, string> = {
  open_targets: 'genetic association',
  pharos: 'druggability',
  depmap: 'dependency',
  pubmed: 'literature',
}

export const STEP_LABEL = {
  resolve: 'Resolve gene',
  plan: 'Plan sources',
  collect: 'Collect evidence',
  score: 'Score',
  reflect: 'Reflect',
  explain: 'Explain',
} as const

export function formatScore(score: number | null | undefined): string {
  return score === null || score === undefined ? '—' : score.toFixed(3)
}

export function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`
}

export function formatMs(ms: number | undefined): string {
  if (ms === undefined) return ''
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms} ms`
}

/** "Dec 21, 05:17" in the viewer's time zone. The API sends UTC with a trailing Z. */
export function formatWhen(iso: string): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString(undefined, {
    month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit',
  })
}

export const TIER_STYLE: Record<Tier, string> = {
  HIGH: 'bg-emerald-100 text-emerald-800 ring-emerald-300',
  MEDIUM: 'bg-amber-100 text-amber-800 ring-amber-300',
  LOW: 'bg-rose-100 text-rose-800 ring-rose-300',
}

/** The data-mode chip text. */
export function modeLabel(mode: Health['mode']): string {
  return mode === 'fixtures' ? 'offline fixtures' : 'live data'
}

/** The LLM chip text: "mock (scripted)" for the mock, "provider / model" otherwise. */
export function llmLabel(llm: Health['llm']): string {
  if (!llm) return 'off'
  if (llm.provider === 'mock') return 'mock (scripted)'
  const name = llm.model ? `${llm.provider} / ${llm.model}` : llm.provider
  return llm.enabled ? name : `${name} (no key)`
}

/** Why the "Use LLM agent" toggle is disabled, or null when it is usable. */
export function llmDisabledReason(llm: Health['llm'] | undefined): string | null {
  if (llm === undefined) return 'Checking the API…'
  if (llm === null) return 'No LLM is configured. Set LLM_PROVIDER (for example mock) and restart the API.'
  if (!llm.enabled) return 'The LLM provider has no API key (set GOOGLE_API_KEY and a model).'
  return null
}

export interface SourceBar {
  source: SourceName
  score: number | null
  detail: string | null
}

/** One entry per source, in a fixed order. A source with no data has score null, never 0. */
export function sourceBars(bundle: EvidenceBundle): SourceBar[] {
  const g = bundle.genetic_evidence
  const p = bundle.druggability_evidence
  const d = bundle.dependency_evidence
  const l = bundle.literature_evidence
  return [
    {
      source: 'open_targets',
      score: g?.score ?? null,
      detail: g
        ? `${g.n_diseases} diseases · top: ${g.top_disease_name} (${g.top_disease_score.toFixed(2)})`
        : null,
    },
    {
      source: 'pharos',
      score: p?.score ?? null,
      detail: p ? `${p.development_level} · ${p.n_drugs} drugs · ${p.n_ligands} ligands` : null,
    },
    {
      source: 'depmap',
      score: d?.score ?? null,
      detail: d
        ? `dependent in ${d.n_dependent_lines.toLocaleString()} of ${d.n_total_lines.toLocaleString()} cell lines` +
          (d.is_common_essential ? ' · common essential' : '')
        : null,
    },
    {
      source: 'pubmed',
      score: l?.score ?? null,
      detail: l ? `${l.n_publications.toLocaleString()} publications` : null,
    },
  ]
}

export function traceUrl(
  mlflowUiUrl: string,
  experimentId: string | null,
  traceId: string,
): string {
  const base = mlflowUiUrl.replace(/\/+$/, '')
  const query = new URLSearchParams({ selectedEvaluationId: traceId, traceId })
  return experimentId
    ? `${base}/#/experiments/${experimentId}/traces?${query.toString()}`
    : `${base}/#/experiments`
}
