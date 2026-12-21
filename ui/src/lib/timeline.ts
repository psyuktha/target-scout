import type { PlanData, ReflectData, SourceName, SourceStatus, StepName, StreamEvent } from '../api/types'
import { SOURCE_NAMES } from './format'

export type RowStatus = 'waiting' | 'running' | 'done' | 'failed' | 'skipped'
export type SourceRowStatus = 'running' | SourceStatus

export interface SourceRow {
  source: SourceName
  status: SourceRowStatus
  durationMs?: number
  message: string
}

export interface StepRow {
  key: string
  step: StepName
  round: number
  status: RowStatus
  durationMs?: number
  summary?: string
  plan?: PlanData
  reflect?: ReflectData
  sources: SourceRow[]
}

export interface TimelineState {
  useLlm: boolean
  rows: StepRow[]
  finished: boolean
  /** What the planner chose (used to pre-fill the first collect group). */
  planned: SourceName[] | null
  /** What a `retry` reflection asked for (used to pre-fill the next collect group). */
  retrying: SourceName[] | null
}

const ORDER: StepName[] = ['resolve', 'plan', 'collect', 'score', 'reflect', 'explain']

export const initialTimeline: TimelineState = {
  useLlm: false, rows: [], finished: false, planned: null, retrying: null,
}

function newRow(step: StepName, round: number, status: RowStatus = 'waiting'): StepRow {
  return { key: `${step}-${round}`, step, round, status, sources: [] }
}

/** Rows sort by round, then pipeline order; `explain` is always last. */
function sortKey(row: Pick<StepRow, 'step' | 'round'>): number {
  return row.step === 'explain' ? Infinity : row.round * 10 + ORDER.indexOf(row.step)
}

function insertRow(rows: StepRow[], row: StepRow): StepRow[] {
  const at = rows.findIndex((r) => sortKey(r) > sortKey(row))
  return at === -1 ? [...rows, row] : [...rows.slice(0, at), row, ...rows.slice(at)]
}

function update(rows: StepRow[], key: string, change: (row: StepRow) => StepRow): StepRow[] {
  return rows.map((r) => (r.key === key ? change(r) : r))
}

/** The row an event belongs to: the running row of that step, else the latest row of it. */
function target(rows: StepRow[], step: StepName): StepRow | undefined {
  const mine = rows.filter((r) => r.step === step)
  return mine.findLast((r) => r.status === 'running') ?? mine.at(-1)
}

export function startTimeline(useLlm: boolean): TimelineState {
  const steps = ORDER.filter((s) => useLlm || (s !== 'plan' && s !== 'reflect'))
  return { ...initialTimeline, useLlm, rows: steps.map((s) => newRow(s, 1)) }
}

/** Apply one stream event. Pure: the same events always give the same timeline. */
export function reduceTimeline(state: TimelineState, event: StreamEvent): TimelineState {
  switch (event.type) {
    case 'run_start':
      return startTimeline(event.data.use_llm)

    case 'step_start': {
      // The API reports the collection round on every step; explain happens once, after them.
      const { step } = event.data
      const round = step === 'explain' ? 1 : event.data.round
      let rows = state.rows
      const key = `${step}-${round}`
      if (!rows.some((r) => r.key === key)) rows = insertRow(rows, newRow(step, round))
      const sources: SourceName[] =
        step === 'collect'
          ? (round > 1 ? state.retrying : state.planned) ?? SOURCE_NAMES
          : []
      return {
        ...state,
        rows: update(rows, key, (r) => ({
          ...r,
          status: 'running',
          sources: sources.map((source) => ({ source, status: 'running', message: '' })),
        })),
      }
    }

    case 'plan': {
      const row = target(state.rows, 'plan')
      const rows = row
        ? state.rows
        : insertRow(state.rows, newRow('plan', 1, 'running'))
      const key = row?.key ?? 'plan-1'
      return {
        ...state,
        planned: event.data.sources,
        rows: update(rows, key, (r) => ({ ...r, plan: event.data })),
      }
    }

    case 'source_result': {
      const row = target(state.rows, 'collect')
      if (!row) return state
      const result: SourceRow = {
        source: event.data.source,
        status: event.data.status,
        durationMs: event.data.duration_ms,
        message: event.data.message,
      }
      return {
        ...state,
        rows: update(state.rows, row.key, (r) => ({
          ...r,
          sources: r.sources.some((s) => s.source === result.source)
            ? r.sources.map((s) => (s.source === result.source ? result : s))
            : [...r.sources, result],
        })),
      }
    }

    case 'reflect': {
      const row = target(state.rows, 'reflect')
      const rows = row
        ? state.rows
        : insertRow(state.rows, newRow('reflect', 1, 'running'))
      const key = row?.key ?? 'reflect-1'
      return {
        ...state,
        retrying: event.data.action === 'retry' ? event.data.sources : null,
        rows: update(rows, key, (r) => ({ ...r, reflect: event.data })),
      }
    }

    case 'step_end': {
      const row = target(state.rows, event.data.step)
      if (!row) return state
      return {
        ...state,
        rows: update(state.rows, row.key, (r) => ({
          ...r,
          status: 'done',
          durationMs: event.data.duration_ms,
          summary: event.data.summary,
        })),
      }
    }

    case 'result':
      return finish(state, 'done')

    case 'error':
      return finish(state, 'failed', event.data.code)
  }
}

/**
 * The run is over. Plan and reflect rows that never got an event are removed (the UI hides
 * them); other unstarted rows become skipped; on error the running row is marked failed, and
 * a gene_not_found error marks the resolve step failed even though it had ended.
 */
function finish(state: TimelineState, outcome: 'done' | 'failed', errorCode?: string): TimelineState {
  const rows = state.rows
    .filter((r) => !(r.status === 'waiting' && (r.step === 'plan' || r.step === 'reflect')))
    .map((r): StepRow => {
      // The resolver answered, but with "no such gene": that step did not succeed.
      if (errorCode === 'gene_not_found' && r.step === 'resolve') return { ...r, status: 'failed' }
      if (r.status === 'running') return { ...r, status: outcome === 'failed' ? 'failed' : 'done' }
      if (r.status === 'waiting') return { ...r, status: 'skipped' }
      return r
    })
  return { ...state, rows, finished: true }
}

/** Heading text for a row: "Collect evidence", or "Collect evidence · round 2". */
export function rowTitle(row: StepRow, label: Record<StepName, string>): string {
  return row.round > 1 ? `${label[row.step]} · round ${row.round}` : label[row.step]
}
