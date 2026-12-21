import { useCallback, useEffect, useReducer, useRef } from 'react'
import { ApiError, getResult } from '../api/client'
import { streamAnalysis } from '../api/stream'
import type { ResultListItem } from '../api/types'
import { analysisReducer, initialAnalysis } from '../lib/analysis'

/** One analysis at a time: a live stream, or a cached run loaded from the sidebar. */
export function useAnalysis(onFinished?: () => void) {
  const [state, dispatch] = useReducer(analysisReducer, initialAnalysis)
  const closeStream = useRef<(() => void) | null>(null)
  const finished = useRef(onFinished)
  finished.current = onFinished

  const stop = useCallback(() => {
    closeStream.current?.()
    closeStream.current = null
  }, [])

  useEffect(() => stop, [stop])

  const run = useCallback(
    (gene: string, disease: string, useLlm: boolean) => {
      stop()
      const symbol = gene.trim()
      dispatch({ type: 'start', gene: symbol, useLlm })
      closeStream.current = streamAnalysis({ gene: symbol, disease, useLlm }, (event) => {
        dispatch({ type: 'event', event })
        if (event.type === 'result') finished.current?.()
      })
    },
    [stop],
  )

  /** Show a cached run instantly, without re-running it. */
  const loadCached = useCallback(
    async (item: ResultListItem) => {
      stop()
      try {
        const bundle = await getResult(item.gene)
        dispatch({ type: 'cached', bundle, tier: item.tier, cachedAt: item.created_at })
      } catch (e) {
        const err = e instanceof ApiError ? e : new ApiError('internal', String(e))
        dispatch({ type: 'start', gene: item.gene, useLlm: false })
        dispatch({ type: 'event', event: { type: 'error', data: { code: err.code, message: err.message } } })
      }
    },
    [stop],
  )

  return { state, run, loadCached }
}
