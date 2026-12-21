import { useState, type KeyboardEvent } from 'react'

export const MIN_GENES = 2
export const MAX_GENES = 6
const SYMBOL = /^[A-Za-z0-9][A-Za-z0-9._-]{0,29}$/

/** Split typed or pasted text into symbols (comma, space, semicolon or newline separated). */
export function parseSymbols(text: string): string[] {
  return text.split(/[\s,;]+/).map((s) => s.trim().toUpperCase()).filter(Boolean)
}

/** Chip input for 2-6 gene symbols. Enter, comma or space adds one; Backspace removes the last. */
export function GeneChips({
  genes, onChange, disabled = false,
}: {
  genes: string[]
  onChange: (genes: string[]) => void
  disabled?: boolean
}) {
  const [draft, setDraft] = useState('')
  const [problem, setProblem] = useState<string | null>(null)

  const commit = (text: string) => {
    const next = [...genes]
    let issue: string | null = null
    for (const symbol of parseSymbols(text)) {
      if (!SYMBOL.test(symbol)) issue = `“${symbol}” is not a valid gene symbol`
      else if (next.includes(symbol)) issue = `${symbol} is already in the list`
      else if (next.length >= MAX_GENES) issue = `At most ${MAX_GENES} genes`
      else next.push(symbol)
    }
    setProblem(issue)
    if (next.length !== genes.length) onChange(next)
    setDraft('')
  }

  const onKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' || e.key === ',' || e.key === ' ') {
      if (draft.trim()) {
        e.preventDefault()
        commit(draft)
      }
    } else if (e.key === 'Backspace' && !draft && genes.length > 0) {
      onChange(genes.slice(0, -1))
    }
  }

  return (
    <div>
      <div className="flex min-h-[42px] flex-wrap items-center gap-1.5 rounded-md border border-slate-300 bg-white px-2 py-1.5 focus-within:border-blue-500 focus-within:ring-1 focus-within:ring-blue-500">
        {genes.map((g) => (
          <span key={g} className="inline-flex items-center gap-1 rounded-full bg-blue-50 py-0.5 pl-2.5 pr-1 font-mono text-xs font-semibold text-blue-800 ring-1 ring-inset ring-blue-200">
            {g}
            <button
              type="button"
              disabled={disabled}
              aria-label={`Remove ${g}`}
              onClick={() => onChange(genes.filter((x) => x !== g))}
              className="flex h-4 w-4 items-center justify-center rounded-full text-blue-600 hover:bg-blue-200"
            >
              ×
            </button>
          </span>
        ))}
        <input
          value={draft}
          disabled={disabled || genes.length >= MAX_GENES}
          onChange={(e) => setDraft(e.target.value.toUpperCase())}
          onKeyDown={onKeyDown}
          onBlur={() => draft.trim() && commit(draft)}
          onPaste={(e) => {
            e.preventDefault()
            commit(e.clipboardData.getData('text'))
          }}
          aria-label="Add a gene"
          placeholder={genes.length === 0 ? 'Type a gene and press Enter' : genes.length >= MAX_GENES ? '' : 'Add another…'}
          autoComplete="off"
          spellCheck={false}
          className="min-w-[120px] flex-1 bg-transparent px-1 py-0.5 font-mono text-sm placeholder:font-sans focus:outline-none"
        />
      </div>
      <p className={`mt-1 text-xs ${problem ? 'text-rose-700' : 'text-slate-500'}`} role={problem ? 'alert' : undefined}>
        {problem ?? `${genes.length} of ${MIN_GENES}–${MAX_GENES} genes`}
      </p>
    </div>
  )
}
