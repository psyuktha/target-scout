import { createContext, useContext, type ReactNode } from 'react'
import { getHealth } from '../api/client'
import type { Health } from '../api/types'
import { useFetch, type FetchState } from './useFetch'

const HealthContext = createContext<FetchState<Health> | null>(null)

/** Loads /api/health once for the whole app (header chips, LLM toggle, MLflow link). */
export function HealthProvider({ children }: { children: ReactNode }) {
  const state = useFetch(getHealth)
  return <HealthContext.Provider value={state}>{children}</HealthContext.Provider>
}

export function useHealth(): FetchState<Health> {
  const value = useContext(HealthContext)
  if (!value) throw new Error('useHealth must be used inside HealthProvider')
  return value
}
