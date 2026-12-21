import type { GeneSummary, Tier } from '../api/types'

export type SortKey =
  | 'gene' | 'tier' | 'aggregate_score'
  | 'genetic_score' | 'druggability_score' | 'dependency_score' | 'literature_score'
export type SortDir = 'asc' | 'desc'

const TIER_RANK: Record<Tier, number> = { LOW: 0, MEDIUM: 1, HIGH: 2 }

function value(row: GeneSummary, key: SortKey): string | number | null {
  if (key === 'gene') return row.gene
  if (key === 'tier') return row.tier === null ? null : TIER_RANK[row.tier]
  return row[key]
}

/** Sort rows by a column. A missing value (no data) always sorts last, in either direction. */
export function sortRows(rows: GeneSummary[], key: SortKey, dir: SortDir): GeneSummary[] {
  const sign = dir === 'asc' ? 1 : -1
  return [...rows].sort((a, b) => {
    const x = value(a, key)
    const y = value(b, key)
    if (x === null && y === null) return a.gene.localeCompare(b.gene)
    if (x === null) return 1
    if (y === null) return -1
    const order = typeof x === 'string' ? x.localeCompare(y as string) : x - (y as number)
    return order === 0 ? a.gene.localeCompare(b.gene) : sign * order
  })
}

/** Rows for the grouped bar chart. A source with no data stays null so no bar is drawn. */
export function chartData(rows: GeneSummary[]) {
  return rows.map((r) => ({
    gene: r.gene,
    open_targets: r.genetic_score,
    pharos: r.druggability_score,
    depmap: r.dependency_score,
    pubmed: r.literature_score,
  }))
}
