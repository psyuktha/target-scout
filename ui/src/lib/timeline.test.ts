import { describe, expect, it } from 'vitest'
import type { StreamEvent } from '../api/types'
import { initialTimeline, reduceTimeline, rowTitle, type TimelineState } from './timeline'
import { STEP_LABEL } from './format'

const run = (events: StreamEvent[]): TimelineState =>
  events.reduce(reduceTimeline, initialTimeline)

const start = (step: 'resolve' | 'plan' | 'collect' | 'score' | 'reflect' | 'explain', round = 1): StreamEvent =>
  ({ type: 'step_start', data: { step, round } })
const end = (step: 'resolve' | 'plan' | 'collect' | 'score' | 'reflect' | 'explain', ms = 10): StreamEvent =>
  ({ type: 'step_end', data: { step, duration_ms: ms, summary: `${step} done` } })
const source = (name: 'open_targets' | 'pharos' | 'depmap' | 'pubmed', status: 'ok' | 'failed' | 'skipped' = 'ok'): StreamEvent =>
  ({ type: 'source_result', data: { source: name, status, duration_ms: 5, message: status === 'ok' ? '' : 'no data' } })
const result = { type: 'result', data: { bundle: {} as never, tier: 'HIGH', trace_id: null } } as StreamEvent

const ALL = ['open_targets', 'pharos', 'depmap', 'pubmed'] as const

function llmRun(): StreamEvent[] {
  return [
    { type: 'run_start', data: { gene: 'EGFR', use_llm: true } },
    start('resolve'), end('resolve'),
    start('plan'), { type: 'plan', data: { sources: [...ALL], reason: 'all four' } }, end('plan'),
    start('collect'), ...ALL.map((s) => source(s)), end('collect'),
    start('score'), end('score'),
    start('reflect'), { type: 'reflect', data: { action: 'accept', reason: 'all answered', sources: [] } }, end('reflect'),
    start('explain'), end('explain'),
    result,
  ]
}

describe('timeline reducer', () => {
  it('lays out a waiting row per step when a run starts', () => {
    const s = run([{ type: 'run_start', data: { gene: 'EGFR', use_llm: true } }])
    expect(s.rows.map((r) => r.step)).toEqual(['resolve', 'plan', 'collect', 'score', 'reflect', 'explain'])
    expect(s.rows.every((r) => r.status === 'waiting')).toBe(true)
  })

  it('has no plan or reflect rows when the LLM is off', () => {
    const s = run([{ type: 'run_start', data: { gene: 'EGFR', use_llm: false } }])
    expect(s.rows.map((r) => r.step)).toEqual(['resolve', 'collect', 'score', 'explain'])
  })

  it('walks a full LLM run to done, with plan, per-source rows and the reflect decision', () => {
    const s = run(llmRun())
    expect(s.finished).toBe(true)
    expect(s.rows.map((r) => [r.step, r.status])).toEqual([
      ['resolve', 'done'], ['plan', 'done'], ['collect', 'done'],
      ['score', 'done'], ['reflect', 'done'], ['explain', 'done'],
    ])
    expect(s.rows[1]?.plan).toEqual({ sources: [...ALL], reason: 'all four' })
    expect(s.rows[2]?.sources.map((x) => [x.source, x.status])).toEqual(ALL.map((x) => [x, 'ok']))
    expect(s.rows[4]?.reflect?.action).toBe('accept')
    expect(s.rows[0]?.durationMs).toBe(10)
  })

  it('pre-fills collect with the planned sources and shows them running', () => {
    const s = run([
      { type: 'run_start', data: { gene: 'X', use_llm: true } },
      start('plan'), { type: 'plan', data: { sources: ['pharos', 'depmap'], reason: 'r' } }, end('plan'),
      start('collect'),
    ])
    const collect = s.rows.find((r) => r.step === 'collect')
    expect(collect?.sources.map((x) => [x.source, x.status])).toEqual([['pharos', 'running'], ['depmap', 'running']])
  })

  it('removes plan and reflect rows that never receive an event', () => {
    const s = run([
      { type: 'run_start', data: { gene: 'EGFR', use_llm: true } },
      start('resolve'), end('resolve'), start('collect'), ...ALL.map((x) => source(x)), end('collect'),
      start('score'), end('score'), start('explain'), end('explain'), result,
    ])
    expect(s.rows.map((r) => r.step)).toEqual(['resolve', 'collect', 'score', 'explain'])
  })

  it('adds a "round 2" collect group when reflect retries, limited to the retried sources', () => {
    const s = run([
      { type: 'run_start', data: { gene: 'X', use_llm: true } },
      start('plan'), { type: 'plan', data: { sources: [...ALL], reason: 'r' } }, end('plan'),
      start('collect'), source('open_targets'), source('pharos', 'failed'), source('depmap'), source('pubmed'), end('collect'),
      start('score'), end('score'),
      start('reflect'), { type: 'reflect', data: { action: 'retry', reason: 'PHAROS empty', sources: ['pharos'] } }, end('reflect'),
      start('collect', 2),
    ])
    expect(s.rows.map((r) => `${r.step}-${r.round}`)).toEqual([
      'resolve-1', 'plan-1', 'collect-1', 'score-1', 'reflect-1', 'collect-2', 'explain-1',
    ])
    const second = s.rows.find((r) => r.key === 'collect-2')
    expect(second?.status).toBe('running')
    expect(second?.sources.map((x) => x.source)).toEqual(['pharos'])
    expect(rowTitle(second as never, STEP_LABEL)).toBe('Collect evidence · round 2')
    expect(s.rows.find((r) => r.key === 'collect-1')?.sources.find((x) => x.source === 'pharos')?.status).toBe('failed')
  })

  it('keeps rounds ordered when score and reflect run again', () => {
    const s = run([
      { type: 'run_start', data: { gene: 'X', use_llm: true } },
      start('collect', 2), end('collect'), start('score', 2), end('score'), start('reflect', 2),
    ])
    expect(s.rows.map((r) => `${r.step}-${r.round}`)).toEqual([
      'resolve-1', 'plan-1', 'collect-1', 'score-1', 'reflect-1', 'collect-2', 'score-2', 'reflect-2', 'explain-1',
    ])
  })

  it('marks the running row failed and the rest skipped on error', () => {
    const s = run([
      { type: 'run_start', data: { gene: 'ZZZ', use_llm: false } },
      start('resolve'), { type: 'error', data: { code: 'gene_not_found', message: 'nope' } },
    ])
    expect(s.rows.map((r) => [r.step, r.status])).toEqual([
      ['resolve', 'failed'], ['collect', 'skipped'], ['score', 'skipped'], ['explain', 'skipped'],
    ])
    expect(s.finished).toBe(true)
  })

  it('shows one explain row even when the API reports it with a later round', () => {
    const s = run([
      { type: 'run_start', data: { gene: 'X', use_llm: true } },
      start('collect', 2), end('collect'), start('explain', 2), end('explain'),
    ])
    expect(s.rows.filter((r) => r.step === 'explain').map((r) => [r.key, r.status])).toEqual([['explain-1', 'done']])
  })

  it('marks the resolve step failed when the gene does not exist, although it had ended', () => {
    const s = run([
      { type: 'run_start', data: { gene: 'ZZZ', use_llm: false } },
      start('resolve'), end('resolve'),
      { type: 'error', data: { code: 'gene_not_found', message: 'nope' } },
    ])
    expect(s.rows.map((r) => [r.step, r.status])).toEqual([
      ['resolve', 'failed'], ['collect', 'skipped'], ['score', 'skipped'], ['explain', 'skipped'],
    ])
  })

  it('records a failed source without failing the step', () => {
    const s = run([
      { type: 'run_start', data: { gene: 'X', use_llm: false } },
      start('collect'), source('open_targets'), source('pharos', 'failed'), end('collect'),
    ])
    const collect = s.rows.find((r) => r.step === 'collect')
    expect(collect?.status).toBe('done')
    expect(collect?.sources.find((x) => x.source === 'pharos')?.status).toBe('failed')
  })
})
