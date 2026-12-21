import { useEffect, useState, type FormEvent } from 'react'
import { useHealth } from '../hooks/useHealth'
import { llmDisabledReason } from '../lib/format'
import { ExampleChips } from './States'

export interface InputBarProps {
  running: boolean
  initialGene?: string
  /** The gene on screen (a run, or a cached run opened from the sidebar); the field follows it. */
  shownGene?: string
  onRun: (gene: string, disease: string, useLlm: boolean) => void
}

export function InputBar({ running, initialGene = '', shownGene = '', onRun }: InputBarProps) {
  const { data: health } = useHealth()
  const [gene, setGene] = useState(initialGene)
  const [disease, setDisease] = useState('')
  const [wantLlm, setWantLlm] = useState(true)
  useEffect(() => {
    if (shownGene) setGene(shownGene)
  }, [shownGene])

  const disabledReason = llmDisabledReason(health ? health.llm : undefined)
  const llmOn = disabledReason === null && wantLlm

  const submit = (e?: FormEvent) => {
    e?.preventDefault()
    if (gene.trim() && !running) onRun(gene, disease, llmOn)
  }
  const pick = (symbol: string) => {
    setGene(symbol)
    if (!running) onRun(symbol, disease, llmOn)
  }

  return (
    <form onSubmit={submit} className="space-y-3 rounded-lg border border-slate-200 bg-white p-4">
      <div className="flex flex-wrap items-end gap-3">
        <label className="flex flex-col gap-1 text-xs font-medium text-slate-600">
          Gene symbol
          <input
            value={gene}
            onChange={(e) => setGene(e.target.value.toUpperCase())}
            placeholder="e.g. EGFR"
            aria-label="Gene symbol"
            autoComplete="off"
            spellCheck={false}
            className="w-44 rounded-md border border-slate-300 px-3 py-2 font-mono text-sm text-slate-900 placeholder:font-sans focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
          />
        </label>
        <label className="flex flex-col gap-1 text-xs font-medium text-slate-600">
          Disease (optional)
          <input
            value={disease}
            onChange={(e) => setDisease(e.target.value)}
            placeholder="default: cancer"
            aria-label="Disease (optional)"
            className="w-52 rounded-md border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
          />
        </label>
        <label
          title={disabledReason ?? 'Let the LLM agent plan the sources and review the evidence'}
          className={`flex items-center gap-2 pb-2 text-sm ${disabledReason ? 'cursor-not-allowed text-slate-400' : 'text-slate-700'}`}
        >
          <input
            type="checkbox"
            role="switch"
            checked={llmOn}
            disabled={disabledReason !== null}
            onChange={(e) => setWantLlm(e.target.checked)}
            className="h-4 w-4 accent-blue-600"
          />
          Use LLM agent
        </label>
        <button
          type="submit"
          disabled={!gene.trim() || running}
          className="rounded-md bg-blue-600 px-5 py-2 text-sm font-semibold text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-slate-300"
        >
          {running ? 'Running…' : 'Run'}
        </button>
      </div>
      <div className="flex items-center gap-2 text-xs text-slate-500">
        <span>Examples:</span>
        <ExampleChips onPick={pick} />
      </div>
    </form>
  )
}
