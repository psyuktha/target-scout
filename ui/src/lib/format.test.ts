import { describe, expect, it } from 'vitest'
import type { EvidenceBundle } from '../api/types'
import { formatMs, formatScore, llmDisabledReason, llmLabel, modeLabel, sourceBars, traceUrl } from './format'

const bundle = (over: Partial<EvidenceBundle>): EvidenceBundle => ({
  target_symbol: 'X', target_ensembl_id: null, genetic_evidence: null, druggability_evidence: null,
  dependency_evidence: null, literature_evidence: null, aggregate_score: null, explanation: null,
  status: 'done', errors: [], created_at: '', completed_at: null, metadata: {}, ...over,
})

describe('source bars', () => {
  it('uses null, never zero, for a source with no data', () => {
    const bars = sourceBars(bundle({}))
    expect(bars.map((b) => b.source)).toEqual(['open_targets', 'pharos', 'depmap', 'pubmed'])
    expect(bars.every((b) => b.score === null && b.detail === null)).toBe(true)
  })

  it('keeps a real zero score as 0 (data was found, it just scored zero)', () => {
    const bars = sourceBars(bundle({ literature_evidence: { score: 0, n_publications: 0, retrieved_at: '', metadata: {} } }))
    expect(bars.find((b) => b.source === 'pubmed')?.score).toBe(0)
  })
})

describe('labels', () => {
  it('shows the mock plainly and a real model as provider / model', () => {
    expect(llmLabel({ enabled: true, provider: 'mock', model: 'scripted' })).toBe('mock (scripted)')
    expect(llmLabel({ enabled: true, provider: 'google_genai', model: 'gemini-x' })).toBe('google_genai / gemini-x')
    expect(llmLabel({ enabled: false, provider: 'google_genai', model: 'gemini-x' })).toBe('google_genai / gemini-x (no key)')
    expect(llmLabel(null)).toBe('off')
  })

  it('names the data mode', () => {
    expect(modeLabel('fixtures')).toBe('offline fixtures')
    expect(modeLabel('live')).toBe('live data')
  })

  it('disables the LLM toggle only when there is no usable LLM', () => {
    expect(llmDisabledReason(null)).toMatch(/No LLM/)
    expect(llmDisabledReason({ enabled: false, provider: 'google_genai', model: 'm' })).toMatch(/API key/)
    expect(llmDisabledReason({ enabled: true, provider: 'mock', model: 'scripted' })).toBeNull()
    expect(llmDisabledReason(undefined)).not.toBeNull() // still loading
  })

  it('formats scores and durations', () => {
    expect(formatScore(0.72345)).toBe('0.723')
    expect(formatScore(null)).toBe('—')
    expect(formatMs(850)).toBe('850 ms')
    expect(formatMs(1500)).toBe('1.5 s')
    expect(formatMs(undefined)).toBe('')
  })
})

describe('traceUrl', () => {
  it('deep-links to the trace inside its experiment', () => {
    expect(traceUrl('http://localhost:5000/', '3', 'tr-abc')).toBe(
      'http://localhost:5000/#/experiments/3/traces?selectedEvaluationId=tr-abc&traceId=tr-abc',
    )
  })
})
