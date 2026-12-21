import type { ReactNode } from 'react'
import { EXAMPLE_GENES } from '../lib/format'

export function Skeleton({ className = '' }: { className?: string }) {
  return <div aria-hidden className={`animate-pulse rounded bg-slate-200 ${className}`} />
}

/** An error from the API or the network, with the message the API sent. The form stays usable. */
export function ErrorBanner({
  title = 'Something went wrong',
  message,
  onRetry,
}: {
  title?: string
  message: string
  onRetry?: () => void
}) {
  return (
    <div role="alert" className="flex items-start gap-3 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-900">
      <span aria-hidden className="mt-0.5 font-bold">!</span>
      <div className="min-w-0 flex-1">
        <p className="font-semibold">{title}</p>
        <p className="break-words">{message}</p>
      </div>
      {onRetry && (
        <button onClick={onRetry} className="rounded border border-rose-300 bg-white px-2 py-1 text-xs font-medium hover:bg-rose-100">
          Retry
        </button>
      )}
    </div>
  )
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-lg border border-dashed border-slate-300 bg-white p-6 text-center text-sm text-slate-600">
      <p className="font-medium text-slate-800">{title}</p>
      {children && <div className="mt-1">{children}</div>}
    </div>
  )
}

export function ExampleChips({ onPick, disabled = false }: { onPick: (gene: string) => void; disabled?: boolean }) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      {EXAMPLE_GENES.map((gene) => (
        <button
          key={gene}
          type="button"
          disabled={disabled}
          onClick={() => onPick(gene)}
          className="rounded-full border border-slate-300 bg-white px-3 py-1 text-xs font-medium text-slate-700 hover:border-blue-400 hover:text-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {gene}
        </button>
      ))}
    </div>
  )
}

/** The gene is not real (or not recorded): a clear message plus example chips as suggestions. */
export function UnknownGene({
  message,
  onPick,
  label = 'Try one of these instead',
}: {
  message: string
  onPick: (gene: string) => void
  label?: string
}) {
  return (
    <div role="alert" className="space-y-3 rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
      <p className="font-semibold">Gene not found</p>
      <p className="break-words">{message}</p>
      <div className="space-y-1.5">
        <p className="text-xs text-amber-800">{label}</p>
        <ExampleChips onPick={onPick} />
      </div>
    </div>
  )
}

export function TierBadge({ tier, size = 'md' }: { tier: 'HIGH' | 'MEDIUM' | 'LOW'; size?: 'sm' | 'md' | 'lg' }) {
  const styles = {
    HIGH: 'bg-emerald-100 text-emerald-800 ring-emerald-300',
    MEDIUM: 'bg-amber-100 text-amber-800 ring-amber-300',
    LOW: 'bg-rose-100 text-rose-800 ring-rose-300',
  }[tier]
  const sizes = { sm: 'px-1.5 py-0.5 text-[10px]', md: 'px-2 py-0.5 text-xs', lg: 'px-3 py-1 text-sm' }[size]
  return (
    <span className={`inline-block rounded-full font-bold tracking-wide ring-1 ring-inset ${styles} ${sizes}`}>
      {tier}
    </span>
  )
}

export function Chip({ children, tone = 'slate', title }: { children: ReactNode; tone?: 'slate' | 'blue' | 'amber' | 'green' | 'red'; title?: string }) {
  const tones = {
    slate: 'bg-slate-100 text-slate-700 ring-slate-200',
    blue: 'bg-blue-50 text-blue-800 ring-blue-200',
    amber: 'bg-amber-50 text-amber-800 ring-amber-300',
    green: 'bg-emerald-50 text-emerald-800 ring-emerald-200',
    red: 'bg-rose-50 text-rose-800 ring-rose-200',
  }[tone]
  return (
    <span title={title} className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ring-inset ${tones}`}>
      {children}
    </span>
  )
}
