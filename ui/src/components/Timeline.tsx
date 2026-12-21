import type { SourceName } from '../api/types'
import { formatMs, SOURCE_LABEL, STEP_LABEL } from '../lib/format'
import { rowTitle, type RowStatus, type SourceRow, type SourceRowStatus, type StepRow, type TimelineState } from '../lib/timeline'
import { Chip } from './States'

const STATUS_TEXT: Record<RowStatus | SourceRowStatus, string> = {
  waiting: 'waiting', running: 'running', done: 'done', ok: 'ok',
  failed: 'failed', skipped: 'skipped',
}

/** A status icon that also has text for screen readers; shape and colour both differ. */
function StatusIcon({ status }: { status: RowStatus | SourceRowStatus }) {
  const base = 'flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[11px] font-bold'
  const look: Record<RowStatus | SourceRowStatus, [string, string]> = {
    waiting: ['border border-slate-300 text-slate-300', ''],
    running: ['bg-blue-100 text-blue-600', '●'],
    done: ['bg-emerald-100 text-emerald-700', '✓'],
    ok: ['bg-emerald-100 text-emerald-700', '✓'],
    failed: ['bg-rose-100 text-rose-700', '✕'],
    skipped: ['bg-slate-100 text-slate-500', '–'],
  }
  const [cls, glyph] = look[status]
  return (
    <span role="img" aria-label={STATUS_TEXT[status]} className={`${base} ${cls} ${status === 'running' ? 'running-dot' : ''}`}>
      {glyph}
    </span>
  )
}

function SourceLine({ row }: { row: SourceRow }) {
  return (
    <li className="flex items-center gap-2 py-0.5 text-sm" data-testid={`source-${row.source}`}>
      <StatusIcon status={row.status} />
      <span className="font-medium text-slate-700">{SOURCE_LABEL[row.source]}</span>
      {row.status === 'failed' && (
        <span className="whitespace-nowrap" title={row.message || 'no data'}><Chip tone="amber">⚠ no data</Chip></span>
      )}
      {row.status === 'skipped' && <span className="whitespace-nowrap" title={row.message}><Chip tone="slate">skipped</Chip></span>}
      <span className="ml-auto whitespace-nowrap text-xs tabular-nums text-slate-400">{formatMs(row.durationMs)}</span>
    </li>
  )
}

function Sources({ list }: { list: SourceName[] }) {
  return (
    <p className="text-sm text-slate-700">
      {list.map((s) => SOURCE_LABEL[s]).join(', ') || 'none'}
    </p>
  )
}

function Row({ row }: { row: StepRow }) {
  const dim = row.status === 'waiting' || row.status === 'skipped'
  return (
    <li className="relative flex gap-3 pb-4 last:pb-0" data-testid={`step-${row.key}`}>
      <div className="flex flex-col items-center">
        <StatusIcon status={row.status} />
        <div className="mt-1 w-px flex-1 bg-slate-200" />
      </div>
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline gap-2">
          <h3 className={`text-sm font-semibold ${dim ? 'text-slate-400' : 'text-slate-900'}`}>
            {rowTitle(row, STEP_LABEL)}
          </h3>
          <span className="ml-auto text-xs tabular-nums text-slate-400">{formatMs(row.durationMs)}</span>
        </div>
        {row.summary && <p className="text-xs text-slate-500">{row.summary}</p>}
        {row.plan && (
          <div className="mt-1 rounded-md bg-slate-50 p-2">
            <p className="text-[11px] font-medium uppercase tracking-wide text-slate-400">Chosen sources</p>
            <Sources list={row.plan.sources} />
            <p className="mt-1 text-xs text-slate-500">{row.plan.reason}</p>
          </div>
        )}
        {row.sources.length > 0 && (
          <ul className="mt-1 divide-y divide-slate-100 rounded-md bg-slate-50 px-2 py-1">
            {row.sources.map((s) => <SourceLine key={s.source} row={s} />)}
          </ul>
        )}
        {row.reflect && (
          <div className="mt-1 rounded-md bg-slate-50 p-2 text-sm">
            <Chip tone={row.reflect.action === 'retry' ? 'amber' : 'green'}>
              {row.reflect.action === 'retry' ? '↻ retry' : '✓ accept'}
            </Chip>
            <span className="ml-2 text-slate-600">{row.reflect.reason}</span>
            {row.reflect.action === 'retry' && row.reflect.sources.length > 0 && (
              <p className="mt-1 text-xs text-slate-500">
                Retrying: {row.reflect.sources.map((s) => SOURCE_LABEL[s]).join(', ')}
              </p>
            )}
          </div>
        )}
      </div>
    </li>
  )
}

export function Timeline({ timeline }: { timeline: TimelineState }) {
  return (
    <section aria-label="Agent run" className="rounded-lg border border-slate-200 bg-white p-4">
      <h2 className="mb-3 text-sm font-semibold uppercase tracking-wide text-slate-500">Agent run</h2>
      <ol>{timeline.rows.map((row) => <Row key={row.key} row={row} />)}</ol>
    </section>
  )
}
