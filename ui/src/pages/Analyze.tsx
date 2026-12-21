import { useEffect, useRef } from 'react'
import { useSearchParams } from 'react-router-dom'
import { getResults } from '../api/client'
import { InputBar } from '../components/InputBar'
import { RecentRuns } from '../components/RecentRuns'
import { ResultPanel } from '../components/ResultPanel'
import { EmptyState, ErrorBanner, Skeleton, UnknownGene } from '../components/States'
import { Timeline } from '../components/Timeline'
import { useAnalysis } from '../hooks/useAnalysis'
import { useFetch } from '../hooks/useFetch'
import { useHealth } from '../hooks/useHealth'
import { llmDisabledReason } from '../lib/format'

const UNKNOWN_GENE_CODES = new Set(['gene_not_found', 'no_fixture'])

export default function Analyze() {
  const recent = useFetch(getResults)
  const { state, run, loadCached } = useAnalysis(recent.reload)
  const { data: health } = useHealth()
  const [params, setParams] = useSearchParams()
  const running = state.phase === 'running'

  // /?gene=EGFR (from the Compare table) runs that gene once the API status is known.
  const requested = params.get('gene')
  const autoRan = useRef<string | null>(null)
  useEffect(() => {
    if (!requested || !health || autoRan.current === requested) return
    autoRan.current = requested
    run(requested, '', llmDisabledReason(health.llm) === null)
    setParams({}, { replace: true })
  }, [requested, health, run, setParams])

  const rerun = (gene: string) => run(gene, '', llmDisabledReason(health?.llm) === null)
  const showPanels = state.phase !== 'idle'
  const unknownGene = state.error !== null && UNKNOWN_GENE_CODES.has(state.error.code)

  return (
    <div className="grid grid-cols-[220px_minmax(0,1fr)] gap-6">
      <RecentRuns runs={recent} activeGene={state.gene} onOpen={(item) => { void loadCached(item) }} />
      <div className="min-w-0 space-y-5">
        <InputBar key={requested ?? 'bar'} running={running} initialGene={requested ?? ''} shownGene={state.gene} onRun={run} />

        {state.phase === 'idle' && (
          <EmptyState title="Score a gene to start">
            Enter a gene symbol or pick an example. The agent’s steps appear here as they happen.
          </EmptyState>
        )}

        {state.error && unknownGene && <UnknownGene message={state.error.message} onPick={rerun} />}
        {state.error && !unknownGene && (
          <ErrorBanner
            title={state.error.code === 'connection' ? 'Connection lost' : 'The run failed'}
            message={state.error.message}
            onRetry={state.gene ? () => rerun(state.gene) : undefined}
          />
        )}

        {showPanels && (
          <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1.35fr)] items-start gap-5">
            {state.cachedAt === null ? (
              <Timeline timeline={state.timeline} />
            ) : (
              <EmptyState title="Loaded from a cached run">
                The agent timeline is only shown for live runs.
              </EmptyState>
            )}
            {state.result ? (
              <ResultPanel
                result={state.result}
                cachedAt={state.cachedAt}
                mlflowUiUrl={health?.mlflow_ui_url ?? null}
                mlflowExperimentId={health?.mlflow_experiment_id ?? null}
              />
            ) : (
              running && (
                <div className="space-y-4 rounded-lg border border-slate-200 bg-white p-5" aria-busy="true" aria-label="Result loading">
                  <Skeleton className="h-10 w-40" />
                  {[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-6 w-full" />)}
                  <Skeleton className="h-24 w-full" />
                </div>
              )
            )}
          </div>
        )}
      </div>
    </div>
  )
}
