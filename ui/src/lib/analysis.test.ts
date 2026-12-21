import { describe, expect, it } from 'vitest'
import type { EvidenceBundle, StreamEvent } from '../api/types'
import { analysisReducer, initialAnalysis, type AnalysisState } from './analysis'

const bundle = { target_symbol: 'EGFR', aggregate_score: 0.72 } as EvidenceBundle
const send = (s: AnalysisState, event: StreamEvent) => analysisReducer(s, { type: 'event', event })

describe('analysis reducer', () => {
  it('starts running with a fresh timeline and no result', () => {
    const s = analysisReducer(initialAnalysis, { type: 'start', gene: 'EGFR', useLlm: true })
    expect(s.phase).toBe('running')
    expect(s.result).toBeNull()
    expect(s.timeline.rows.map((r) => r.step)).toContain('plan')
  })

  it('stores the result and finishes', () => {
    let s = analysisReducer(initialAnalysis, { type: 'start', gene: 'EGFR', useLlm: false })
    s = send(s, { type: 'result', data: { bundle, tier: 'HIGH', trace_id: 'tr-1' } })
    expect(s.phase).toBe('done')
    expect(s.result?.trace_id).toBe('tr-1')
  })

  it('stores a server error and keeps its code', () => {
    let s = analysisReducer(initialAnalysis, { type: 'start', gene: 'ZZZ', useLlm: false })
    s = send(s, { type: 'error', data: { code: 'gene_not_found', message: 'no such gene' } })
    expect(s.phase).toBe('error')
    expect(s.error).toEqual({ code: 'gene_not_found', message: 'no such gene' })
  })

  it('ignores a late event from a stream that was already closed', () => {
    const s = send(initialAnalysis, { type: 'result', data: { bundle, tier: 'LOW', trace_id: null } })
    expect(s).toBe(initialAnalysis)
  })

  it('a new run clears the previous result and error', () => {
    let s = analysisReducer(initialAnalysis, { type: 'start', gene: 'A', useLlm: false })
    s = send(s, { type: 'error', data: { code: 'internal', message: 'x' } })
    s = analysisReducer(s, { type: 'start', gene: 'B', useLlm: false })
    expect(s.error).toBeNull()
    expect(s.phase).toBe('running')
  })

  it('shows a cached run without a trace id or timeline', () => {
    const s = analysisReducer(initialAnalysis, { type: 'cached', bundle, tier: 'HIGH', cachedAt: '2026-12-20T12:00:00Z' })
    expect(s.phase).toBe('done')
    expect(s.result?.trace_id).toBeNull()
    expect(s.cachedAt).toBe('2026-12-20T12:00:00Z')
  })
})
