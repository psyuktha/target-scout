import type { ResultListItem } from '../api/types'
import type { FetchState } from '../hooks/useFetch'
import { formatScore, formatWhen } from '../lib/format'
import { EmptyState, ErrorBanner, Skeleton, TierBadge } from './States'

export function RecentRuns({
  runs, activeGene, onOpen,
}: {
  runs: FetchState<ResultListItem[]>
  activeGene: string
  onOpen: (item: ResultListItem) => void
}) {
  const { data, error, loading, reload } = runs
  return (
    <aside aria-label="Recent runs" className="space-y-2">
      <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-500">Recent runs</h2>
      {loading && !data && (
        <div className="space-y-2">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-12 w-full" />)}</div>
      )}
      {error && !data && <ErrorBanner title="Could not load recent runs" message={error.message} onRetry={reload} />}
      {data && data.length === 0 && <EmptyState title="No runs yet">Run a gene to see it here.</EmptyState>}
      {data && data.length > 0 && (
        <ul className="space-y-1.5">
          {data.map((item) => (
            <li key={item.gene}>
              <button
                onClick={() => onOpen(item)}
                aria-current={item.gene === activeGene}
                className={`flex w-full items-center gap-2 rounded-md border px-3 py-2 text-left text-sm hover:border-blue-400 ${
                  item.gene === activeGene ? 'border-blue-500 bg-blue-50' : 'border-slate-200 bg-white'
                }`}
              >
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-mono font-semibold">{item.gene}</span>
                  <span className="block text-[11px] text-slate-400">{formatWhen(item.created_at)}</span>
                </span>
                <span className="flex flex-col items-end gap-0.5">
                  <TierBadge tier={item.tier} size="sm" />
                  <span className="text-xs tabular-nums text-slate-500">{formatScore(item.aggregate_score)}</span>
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </aside>
  )
}

