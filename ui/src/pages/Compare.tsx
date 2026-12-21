import { useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ApiError, compareGenes } from '../api/client'
import type { GeneSummary, SourceName } from '../api/types'
import { GeneChips, MAX_GENES, MIN_GENES } from '../components/GeneChips'
import { Chip, EmptyState, ErrorBanner, ExampleChips, Skeleton, TierBadge, UnknownGene } from '../components/States'
import { chartData, sortRows, type SortDir, type SortKey } from '../lib/compare'
import { formatScore, SOURCE_LABEL } from '../lib/format'

const COLUMNS: { key: SortKey; label: string; numeric: boolean }[] = [
  { key: 'gene', label: 'Gene', numeric: false },
  { key: 'tier', label: 'Tier', numeric: false },
  { key: 'aggregate_score', label: 'Score', numeric: true },
  { key: 'genetic_score', label: 'Open Targets', numeric: true },
  { key: 'druggability_score', label: 'PHAROS', numeric: true },
  { key: 'dependency_score', label: 'DepMap', numeric: true },
  { key: 'literature_score', label: 'PubMed', numeric: true },
]

const SERIES: { source: SourceName; color: string }[] = [
  { source: 'open_targets', color: '#2563eb' },
  { source: 'pharos', color: '#0d9488' },
  { source: 'depmap', color: '#7c3aed' },
  { source: 'pubmed', color: '#d97706' },
]

type Outcome =
  | { kind: 'idle' }
  | { kind: 'loading' }
  | { kind: 'done'; rows: GeneSummary[] }
  | { kind: 'error'; error: ApiError }

const UNKNOWN_GENE_CODES = new Set(['gene_not_found', 'no_fixture'])

function ScoreCell({ score }: { score: number | null }) {
  return score === null
    ? <span className="hatch inline-block rounded px-2 py-0.5 text-xs font-semibold text-slate-500 ring-1 ring-inset ring-slate-300">no data</span>
    : <span className="font-mono tabular-nums">{formatScore(score)}</span>
}

interface TipProps {
  active?: boolean
  label?: string
  rows: GeneSummary[]
}

/** The tooltip says "no data" for a missing source instead of leaving it out. */
function ChartTooltip({ active, label, rows }: TipProps) {
  const row = rows.find((r) => r.gene === label)
  if (!active || !row) return null
  const values: Record<SourceName, number | null> = {
    open_targets: row.genetic_score, pharos: row.druggability_score,
    depmap: row.dependency_score, pubmed: row.literature_score,
  }
  return (
    <div className="rounded-md border border-slate-200 bg-white p-2 text-xs shadow">
      <p className="mb-1 font-mono font-semibold">{row.gene}</p>
      {SERIES.map(({ source, color }) => (
        <p key={source} className="flex items-center gap-2">
          <span className="inline-block h-2 w-2 rounded-sm" style={{ background: color }} />
          <span className="w-24">{SOURCE_LABEL[source]}</span>
          <span className="font-mono">{values[source] === null ? 'no data' : values[source]?.toFixed(3)}</span>
        </p>
      ))}
    </div>
  )
}

function Results({ rows, onOpen }: { rows: GeneSummary[]; onOpen: (gene: string) => void }) {
  const [sort, setSort] = useState<{ key: SortKey; dir: SortDir }>({ key: 'aggregate_score', dir: 'desc' })
  const sorted = sortRows(rows, sort.key, sort.dir)
  const toggle = (key: SortKey) =>
    setSort((s) => (s.key === key ? { key, dir: s.dir === 'asc' ? 'desc' : 'asc' } : { key, dir: key === 'gene' ? 'asc' : 'desc' }))

  return (
    <div className="space-y-5">
      <div className="overflow-hidden rounded-lg border border-slate-200 bg-white">
        <table className="w-full text-left text-sm">
          <thead className="bg-slate-50 text-xs uppercase tracking-wide text-slate-500">
            <tr>
              {COLUMNS.map((c) => (
                <th
                  key={c.key}
                  scope="col"
                  aria-sort={sort.key === c.key ? (sort.dir === 'asc' ? 'ascending' : 'descending') : 'none'}
                  className={`px-3 py-2 ${c.numeric ? 'text-right' : ''}`}
                >
                  <button onClick={() => toggle(c.key)} className="inline-flex items-center gap-1 font-semibold uppercase hover:text-blue-700">
                    {c.label}
                    <span aria-hidden className="w-3 text-blue-600">{sort.key === c.key ? (sort.dir === 'asc' ? '▲' : '▼') : ''}</span>
                  </button>
                </th>
              ))}
              <th className="px-3 py-2 text-xs">Warnings</th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((r) => (
              <tr
                key={r.gene}
                tabIndex={0}
                onClick={() => onOpen(r.gene)}
                onKeyDown={(e) => e.key === 'Enter' && onOpen(r.gene)}
                aria-label={`Open ${r.gene} in Analyze`}
                className="cursor-pointer border-t border-slate-100 hover:bg-blue-50/60 focus:bg-blue-50 focus:outline-none"
                data-testid={`row-${r.gene}`}
              >
                <td className="px-3 py-2 font-mono font-semibold">{r.gene}</td>
                <td className="px-3 py-2">{r.tier ? <TierBadge tier={r.tier} size="sm" /> : '—'}</td>
                <td className="px-3 py-2 text-right font-mono font-semibold tabular-nums">{formatScore(r.aggregate_score)}</td>
                <td className="px-3 py-2 text-right"><ScoreCell score={r.genetic_score} /></td>
                <td className="px-3 py-2 text-right"><ScoreCell score={r.druggability_score} /></td>
                <td className="px-3 py-2 text-right"><ScoreCell score={r.dependency_score} /></td>
                <td className="px-3 py-2 text-right"><ScoreCell score={r.literature_score} /></td>
                <td className="px-3 py-2">
                  {r.errors.length > 0 && <Chip tone="amber" title={r.errors.join('\n')}>⚠ {r.errors.length}</Chip>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="border-t border-slate-100 px-3 py-2 text-xs text-slate-500">Click a row to open that gene in Analyze.</p>
      </div>

      <section aria-label="Source scores by gene" className="rounded-lg border border-slate-200 bg-white p-4">
        <h2 className="mb-1 text-sm font-semibold uppercase tracking-wide text-slate-500">Source scores</h2>
        <p className="mb-2 text-xs text-slate-500">Scale 0–1. No bar means that source returned no data (the table says “no data”). A real score of 0 is drawn as a thin line.</p>
        <div className="h-72" data-testid="compare-chart">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData(rows)} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="gene" tick={{ fontSize: 12, fontFamily: 'ui-monospace, monospace' }} />
              <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tick={{ fontSize: 12 }} />
              <Tooltip cursor={{ fill: 'rgba(148, 163, 184, 0.15)' }} content={(props) => <ChartTooltip active={props.active} label={props.label as string | undefined} rows={rows} />} />
              <Legend itemSorter={null} formatter={(name: string) => <span className="text-slate-700">{SOURCE_LABEL[name as SourceName]}</span>} />
              {SERIES.map(({ source, color }) => (
                <Bar key={source} dataKey={source} name={source} fill={color} maxBarSize={28} minPointSize={2} isAnimationActive={false} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
  )
}

export default function Compare() {
  const navigate = useNavigate()
  const [genes, setGenes] = useState<string[]>([])
  const [outcome, setOutcome] = useState<Outcome>({ kind: 'idle' })
  const latest = useRef(0)
  const ready = genes.length >= MIN_GENES && genes.length <= MAX_GENES
  const loading = outcome.kind === 'loading'

  const run = async () => {
    if (!ready || loading) return
    const id = ++latest.current
    setOutcome({ kind: 'loading' })
    try {
      const rows = await compareGenes(genes, false)
      if (id === latest.current) setOutcome({ kind: 'done', rows })
    } catch (e) {
      if (id === latest.current) setOutcome({ kind: 'error', error: e instanceof ApiError ? e : new ApiError('internal', String(e)) })
    }
  }

  const addExample = (gene: string) => {
    if (!genes.includes(gene) && genes.length < MAX_GENES) setGenes([...genes, gene])
  }

  return (
    <div className="space-y-5">
      <div className="space-y-3 rounded-lg border border-slate-200 bg-white p-4">
        <div className="flex items-start gap-3">
          <div className="min-w-0 flex-1"><GeneChips genes={genes} onChange={setGenes} disabled={loading} /></div>
          <button
            onClick={() => { void run() }}
            disabled={!ready || loading}
            className="rounded-md bg-blue-600 px-5 py-2 text-sm font-semibold text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {loading ? 'Comparing…' : 'Compare'}
          </button>
        </div>
        <div className="flex items-center gap-2 text-xs text-slate-500">
          <span>Examples:</span>
          <ExampleChips onPick={addExample} disabled={loading} />
        </div>
      </div>

      {outcome.kind === 'idle' && (
        <EmptyState title="Add 2–6 genes to compare">
          Type symbols above or click the examples, then press Compare.
        </EmptyState>
      )}

      {outcome.kind === 'loading' && (
        <div className="space-y-4" aria-busy="true" aria-label="Comparison loading">
          <Skeleton className="h-48 w-full" />
          <Skeleton className="h-72 w-full" />
        </div>
      )}

      {outcome.kind === 'error' && UNKNOWN_GENE_CODES.has(outcome.error.code) && (
        <UnknownGene message={outcome.error.message} onPick={addExample} label="Add one of these instead" />
      )}
      {outcome.kind === 'error' && !UNKNOWN_GENE_CODES.has(outcome.error.code) && (
        <ErrorBanner title="The comparison failed" message={outcome.error.message} onRetry={() => { void run() }} />
      )}

      {outcome.kind === 'done' && <Results rows={outcome.rows} onOpen={(gene) => navigate(`/?gene=${encodeURIComponent(gene)}`)} />}
    </div>
  )
}
