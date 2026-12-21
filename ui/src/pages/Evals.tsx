import { useState } from 'react'
import { getLatestEval } from '../api/client'
import type { EvalCase, EvalReport, ScorerName } from '../api/types'
import { Chip, EmptyState, ErrorBanner, Skeleton, TierBadge } from '../components/States'
import { useFetch } from '../hooks/useFetch'
import { formatMs, formatPercent, formatScore, formatWhen } from '../lib/format'

const SCORERS: { key: ScorerName; label: string; title: string }[] = [
  { key: 'tier_match', label: 'tier', title: 'tier_match: predicted tier equals the golden tier' },
  { key: 'score_in_range', label: 'range', title: 'score_in_range: aggregate score inside the expected band' },
  { key: 'sources_sufficient', label: 'sources', title: 'sources_sufficient: every required source was queried and returned data' },
  { key: 'no_hallucinated_numbers', label: 'grounded', title: 'no_hallucinated_numbers: every number in the explanation is in the evidence' },
]

export function failed(c: EvalCase): boolean {
  return !c.skipped && c.passed === false
}

function Card({ label, value, note, tone }: { label: string; value: string; note?: string; tone?: 'bad' }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white p-4">
      <p className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</p>
      <p className={`mt-1 text-2xl font-bold tabular-nums ${tone === 'bad' ? 'text-rose-700' : 'text-slate-900'}`}>{value}</p>
      {note && <p className="mt-0.5 text-xs text-slate-500">{note}</p>}
    </div>
  )
}

function ScorerChip({ pass, label, title }: { pass: boolean | undefined; label: string; title: string }) {
  if (pass === undefined) return <Chip tone="slate" title={title}>{label} –</Chip>
  return pass
    ? <Chip tone="green" title={title}>{label} ✓ pass</Chip>
    : <Chip tone="red" title={title}>{label} ✕ fail</Chip>
}

function Summary({ report }: { report: EvalReport }) {
  const s = report.summary
  const below = s.pass_rate < s.threshold
  return (
    <div className="grid grid-cols-7 gap-3">
      <Card label="Cases" value={String(s.n_cases)} note={s.n_skipped ? `${s.n_skipped} skipped` : 'none skipped'} />
      <Card label="Pass rate" value={formatPercent(s.pass_rate)} note={`${s.n_passed} passed · threshold ${formatPercent(s.threshold)}`} tone={below ? 'bad' : undefined} />
      <Card label="Tier accuracy" value={formatPercent(s.tier_accuracy)} />
      <Card label="Score in range" value={formatPercent(s.score_in_range_rate)} />
      <Card label="Sources sufficient" value={formatPercent(s.sources_sufficient_rate)} />
      <Card label="Grounded" value={formatPercent(s.grounded_rate)} note="explanation numbers in evidence" />
      <Card label="Avg latency" value={formatMs(s.avg_latency_ms)} />
    </div>
  )
}

function Expected({ c }: { c: EvalCase }) {
  if (c.expected_error) return <span className="font-mono text-xs">{c.expected_error}</span>
  return c.expected_tier ? <TierBadge tier={c.expected_tier} size="sm" /> : <>—</>
}

function Predicted({ c }: { c: EvalCase }) {
  if (c.skipped) return <>—</>
  if (c.predicted_error) return <span className="font-mono text-xs">{c.predicted_error}</span>
  return c.predicted_tier ? <TierBadge tier={c.predicted_tier} size="sm" /> : <>—</>
}

function CaseRow({ c }: { c: EvalCase }) {
  const bad = failed(c)
  return (
    <tr className={`border-t border-slate-100 ${bad ? 'bg-rose-50/60' : ''} ${c.skipped ? 'text-slate-400' : ''}`} data-testid={`case-${c.gene}`}>
      <td className="px-3 py-2 font-mono font-semibold">{c.gene}</td>
      <td className="px-3 py-2"><Expected c={c} /></td>
      <td className="px-3 py-2"><Predicted c={c} /></td>
      <td className="px-3 py-2 text-right font-mono tabular-nums">{formatScore(c.score)}</td>
      <td className="px-3 py-2 font-mono text-xs tabular-nums">
        {c.expected_min === null || c.expected_max === null ? '—' : `${c.expected_min.toFixed(2)} – ${c.expected_max.toFixed(2)}`}
      </td>
      <td className="px-3 py-2">
        {c.skipped ? (
          <Chip tone="slate" title={c.skip_reason}>skipped · {c.skip_reason ?? 'no fixture'}</Chip>
        ) : (
          <div className="flex flex-wrap gap-1">
            {SCORERS.map((s) => <ScorerChip key={s.key} pass={c.scorers[s.key]} label={s.label} title={s.title} />)}
          </div>
        )}
        {c.ungrounded_numbers.length > 0 && (
          <p className="mt-1 text-xs text-rose-700">Not in the evidence: {c.ungrounded_numbers.join(', ')}</p>
        )}
      </td>
      <td className="px-3 py-2 text-right text-xs tabular-nums text-slate-500">{c.skipped ? '' : formatMs(c.latency_ms)}</td>
    </tr>
  )
}

function Report({ report }: { report: EvalReport }) {
  const [failedOnly, setFailedOnly] = useState(false)
  const nFailed = report.cases.filter(failed).length
  const shown = failedOnly ? report.cases.filter(failed) : report.cases

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3 text-sm text-slate-600">
        <h2 className="text-lg font-bold text-slate-900">Latest eval run</h2>
        <Chip tone={report.mode === 'offline' ? 'amber' : 'blue'}>{report.mode === 'offline' ? 'offline · fixtures + mock LLM' : 'live'}</Chip>
        <span>{formatWhen(report.created_at)}</span>
        <span className="font-mono text-xs text-slate-400">{report.run_id}</span>
        <span className="ml-auto">
          {report.mlflow_url ? (
            <a href={report.mlflow_url} target="_blank" rel="noreferrer" className="rounded-md border border-blue-300 bg-blue-50 px-3 py-1.5 font-medium text-blue-800 hover:bg-blue-100">
              Open run in MLflow ↗
            </a>
          ) : (
            <span className="text-xs text-slate-400">No MLflow link recorded for this run</span>
          )}
        </span>
      </div>

      <Summary report={report} />

      <div className="flex items-center gap-3">
        <label className="flex items-center gap-2 text-sm text-slate-700">
          <input type="checkbox" checked={failedOnly} onChange={(e) => setFailedOnly(e.target.checked)} className="h-4 w-4 accent-blue-600" />
          Failed only
        </label>
        <span className="text-xs text-slate-500">{nFailed} of {report.cases.length} cases failed</span>
      </div>

      <div className="overflow-hidden rounded-lg border border-slate-200 bg-white">
        <table className="w-full text-left text-sm">
          <thead className="bg-slate-50 text-xs uppercase tracking-wide text-slate-500">
            <tr>
              <th className="px-3 py-2">Gene</th>
              <th className="px-3 py-2">Expected</th>
              <th className="px-3 py-2">Predicted</th>
              <th className="px-3 py-2 text-right">Score</th>
              <th className="px-3 py-2">Expected range</th>
              <th className="px-3 py-2">Scorers</th>
              <th className="px-3 py-2 text-right">Latency</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((c) => <CaseRow key={c.gene} c={c} />)}
            {shown.length === 0 && (
              <tr><td colSpan={7} className="px-3 py-6 text-center text-slate-500">No failing cases in this run.</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function LoadingSkeleton() {
  return (
    <div className="space-y-5" aria-busy="true" aria-label="Eval report loading">
      <Skeleton className="h-7 w-72" />
      <div className="grid grid-cols-7 gap-3">{Array.from({ length: 7 }, (_, i) => <Skeleton key={i} className="h-20" />)}</div>
      <Skeleton className="h-72 w-full" />
    </div>
  )
}

export default function Evals() {
  const { data, error, loading, reload } = useFetch(getLatestEval)
  if (loading && !data) return <LoadingSkeleton />
  if (error?.code === 'no_eval_report') {
    return (
      <EmptyState title="No eval report yet.">
        Run <code className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs">python evals/run_evals.py</code> and reload.
      </EmptyState>
    )
  }
  if (error) return <ErrorBanner title="Could not load the eval report" message={error.message} onRetry={reload} />
  return data ? <Report report={data} /> : null
}
