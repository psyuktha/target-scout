import { describe, expect, it } from 'vitest'
import type { GeneSummary } from '../api/types'
import { chartData, sortRows } from './compare'
import { parseSymbols } from '../components/GeneChips'

const row = (gene: string, over: Partial<GeneSummary> = {}): GeneSummary => ({
  gene, tier: 'LOW', aggregate_score: 0.1, genetic_score: 0.1, druggability_score: 0.1,
  dependency_score: 0.1, literature_score: 0.1, errors: [], ...over,
})

const rows = [
  row('B', { tier: 'HIGH', aggregate_score: 0.9, druggability_score: null }),
  row('A', { tier: 'MEDIUM', aggregate_score: 0.5, druggability_score: 0.8 }),
  row('C', { tier: 'LOW', aggregate_score: 0.2, druggability_score: 0.3 }),
]

describe('sortRows', () => {
  it('sorts by score in both directions', () => {
    expect(sortRows(rows, 'aggregate_score', 'desc').map((r) => r.gene)).toEqual(['B', 'A', 'C'])
    expect(sortRows(rows, 'aggregate_score', 'asc').map((r) => r.gene)).toEqual(['C', 'A', 'B'])
  })

  it('sorts tiers by rank, not alphabetically', () => {
    expect(sortRows(rows, 'tier', 'desc').map((r) => r.tier)).toEqual(['HIGH', 'MEDIUM', 'LOW'])
  })

  it('sorts by gene name', () => {
    expect(sortRows(rows, 'gene', 'asc').map((r) => r.gene)).toEqual(['A', 'B', 'C'])
  })

  it('puts no-data last in either direction (never treats it as zero)', () => {
    expect(sortRows(rows, 'druggability_score', 'desc').map((r) => r.gene)).toEqual(['A', 'C', 'B'])
    expect(sortRows(rows, 'druggability_score', 'asc').map((r) => r.gene)).toEqual(['C', 'A', 'B'])
  })

  it('does not mutate its input', () => {
    const copy = [...rows]
    sortRows(rows, 'gene', 'desc')
    expect(rows).toEqual(copy)
  })
})

describe('chartData', () => {
  it('keeps a missing source as null so no bar is drawn', () => {
    expect(chartData(rows)[0]).toEqual({ gene: 'B', open_targets: 0.1, pharos: null, depmap: 0.1, pubmed: 0.1 })
  })
})

describe('parseSymbols', () => {
  it('splits pasted lists and upper-cases', () => {
    expect(parseSymbols('egfr, kras;tp53\nbrca1')).toEqual(['EGFR', 'KRAS', 'TP53', 'BRCA1'])
    expect(parseSymbols('  ')).toEqual([])
  })
})
