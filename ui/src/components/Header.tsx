import { NavLink } from 'react-router-dom'
import { useHealth } from '../hooks/useHealth'
import { llmLabel, modeLabel } from '../lib/format'
import { Chip, Skeleton } from './States'

const link = ({ isActive }: { isActive: boolean }) =>
  `rounded-md px-3 py-1.5 text-sm font-medium ${
    isActive ? 'bg-blue-600 text-white' : 'text-slate-600 hover:bg-slate-200'
  }`

export function Header() {
  const { data: health, error, loading, reload } = useHealth()
  return (
    <header className="border-b border-slate-200 bg-white">
      <div className="mx-auto flex max-w-[1360px] items-center gap-6 px-6 py-3">
        <span className="text-lg font-bold tracking-tight text-slate-900">TargetScout</span>
        <nav className="flex gap-1" aria-label="Screens">
          <NavLink to="/" end className={link}>Analyze</NavLink>
          <NavLink to="/compare" className={link}>Compare</NavLink>
          <NavLink to="/evals" className={link}>Evals</NavLink>
        </nav>
        <div className="ml-auto flex items-center gap-2" aria-label="API status">
          {loading && !health && (
            <>
              <Skeleton className="h-6 w-24 rounded-full" />
              <Skeleton className="h-6 w-36 rounded-full" />
            </>
          )}
          {health && (
            <>
              <Chip tone={health.mode === 'fixtures' ? 'amber' : 'green'} title="Data mode (DATA_MODE)">
                Data: {modeLabel(health.mode)}
              </Chip>
              <Chip tone={health.llm ? 'blue' : 'slate'} title="LLM provider / model">
                LLM: {llmLabel(health.llm)}
              </Chip>
            </>
          )}
          {error && !health && (
            <button onClick={reload} className="rounded-full bg-rose-50 px-3 py-1 text-xs font-medium text-rose-800 ring-1 ring-inset ring-rose-200 hover:bg-rose-100">
              API unreachable · retry
            </button>
          )}
        </div>
      </div>
      {health?.mode === 'fixtures' && (
        <div className="border-t border-amber-200 bg-amber-50 px-6 py-1.5 text-center text-xs text-amber-900">
          Offline fixtures: only genes with a recorded fixture can be analysed. Any other gene returns “no fixture”, never made-up data.
        </div>
      )}
    </header>
  )
}
