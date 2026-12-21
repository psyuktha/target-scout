import { useState } from 'react'
import type { EvidenceBundle, ResultData } from '../api/types'
import { formatScore, formatWhen, SOURCE_KIND, SOURCE_LABEL, sourceBars, traceUrl } from '../lib/format'
import { Chip, TierBadge } from './States'

function SourceBars({ bundle }: { bundle: EvidenceBundle }) {
  return (
    <ul className="space-y-3" aria-label="Source scores">
      {sourceBars(bundle).map(({ source, score, detail }) => (
        <li key={source} data-testid={`bar-${source}`}>
          <div className="flex items-baseline justify-between text-sm">
            <span className="font-medium text-slate-800">
              {SOURCE_LABEL[source]} <span className="text-xs font-normal text-slate-400">{SOURCE_KIND[source]}</span>
            </span>
            {score === null ? (
              <span className="text-xs font-semibold text-slate-500">no data</span>
            ) : (
              <span className="font-mono text-sm tabular-nums">{score.toFixed(3)}</span>
            )}
          </div>
          <div
            role="meter"
            aria-label={`${SOURCE_LABEL[source]} score`}
            aria-valuemin={0}
            aria-valuemax={1}
            aria-valuenow={score ?? undefined}
            aria-valuetext={score === null ? 'no data' : score.toFixed(3)}
            className={`mt-1 h-3 overflow-hidden rounded ${score === null ? 'hatch ring-1 ring-inset ring-slate-300' : 'bg-slate-100'}`}
          >
            {score !== null && (
              <div className="h-full rounded bg-blue-500" style={{ width: `${Math.max(0, Math.min(1, score)) * 100}%` }} />
            )}
          </div>
          {detail && <p className="mt-0.5 text-xs text-slate-500">{detail}</p>}
        </li>
      ))}
    </ul>
  )
}

function useCopy(text: string) {
  const [copied, setCopied] = useState(false)
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text)
    } catch {
      const area = document.createElement('textarea')
      area.value = text
      document.body.appendChild(area)
      area.select()
      document.execCommand('copy')
      area.remove()
    }
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }
  return { copied, copy }
}

function download(bundle: EvidenceBundle) {
  const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `${bundle.target_symbol.toLowerCase()}_evidence.json`
  a.click()
  URL.revokeObjectURL(url)
}

export function ResultPanel({
  result, cachedAt, mlflowUiUrl, mlflowExperimentId,
}: {
  result: ResultData
  cachedAt: string | null
  mlflowUiUrl: string | null
  mlflowExperimentId: string | null
}) {
  const { bundle, tier, trace_id: traceId } = result
  const json = JSON.stringify(bundle, null, 2)
  const { copied, copy } = useCopy(json)
  const explanation = bundle.explanation
  const showTrace = Boolean(traceId && mlflowUiUrl)

  return (
    <section aria-label="Result" className="space-y-5 rounded-lg border border-slate-200 bg-white p-5">
      <div className="flex items-start gap-4">
        <div className="min-w-0 flex-1">
          <h2 className="font-mono text-lg font-bold">{bundle.target_symbol}</h2>
          {cachedAt && <p className="text-xs text-slate-500">Cached run from {formatWhen(cachedAt)}. Not re-run.</p>}
        </div>
        <div className="text-right">
          <div className="text-5xl font-bold tabular-nums leading-none" aria-label="Aggregate score">
            {formatScore(bundle.aggregate_score)}
          </div>
          <div className="mt-2"><TierBadge tier={tier} size="lg" /></div>
        </div>
      </div>

      <SourceBars bundle={bundle} />

      {explanation && (
        <div className="space-y-2 border-t border-slate-100 pt-4">
          <h3 className="text-sm font-semibold uppercase tracking-wide text-slate-500">Explanation</h3>
          <p className="text-sm leading-relaxed text-slate-800">{explanation.overall_assessment}</p>
          {explanation.diseases_summary && <p className="text-sm text-slate-600">{explanation.diseases_summary}</p>}
          {explanation.supporting_evidence.length > 0 && (
            <>
              <h4 className="pt-1 text-xs font-semibold uppercase tracking-wide text-slate-500">Supporting evidence</h4>
              <ul className="list-disc space-y-0.5 pl-5 text-sm text-slate-700">
                {explanation.supporting_evidence.map((line, i) => <li key={i}>{line}</li>)}
              </ul>
            </>
          )}
          {explanation.caveats.length > 0 && (
            <>
              <h4 className="pt-1 text-xs font-semibold uppercase tracking-wide text-slate-500">Caveats</h4>
              <ul className="list-disc space-y-0.5 pl-5 text-sm text-slate-700">
                {explanation.caveats.map((line, i) => <li key={i}>{line}</li>)}
              </ul>
            </>
          )}
        </div>
      )}

      {bundle.errors.length > 0 && (
        <div className="rounded-md border border-amber-200 bg-amber-50 p-3" role="status">
          <h3 className="text-sm font-semibold text-amber-900">Warnings</h3>
          <ul className="mt-1 list-disc space-y-0.5 pl-5 text-sm text-amber-900">
            {bundle.errors.map((line, i) => <li key={i}>{line}</li>)}
          </ul>
        </div>
      )}

      <div className="flex flex-wrap items-center gap-2 border-t border-slate-100 pt-4">
        <button onClick={copy} className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium hover:bg-slate-50">
          {copied ? 'Copied ✓' : 'Copy JSON'}
        </button>
        <button onClick={() => download(bundle)} className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-sm font-medium hover:bg-slate-50">
          Download JSON
        </button>
        {showTrace && (
          <a
            href={traceUrl(mlflowUiUrl as string, mlflowExperimentId, traceId as string)}
            target="_blank"
            rel="noreferrer"
            className="rounded-md border border-blue-300 bg-blue-50 px-3 py-1.5 text-sm font-medium text-blue-800 hover:bg-blue-100"
          >
            Open trace in MLflow ↗
          </a>
        )}
        <Chip tone="slate">{bundle.status}</Chip>
      </div>
    </section>
  )
}
