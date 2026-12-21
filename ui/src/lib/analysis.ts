import type { ErrorData, EvidenceBundle, ResultData, StreamEvent, Tier } from '../api/types'
import { initialTimeline, reduceTimeline, startTimeline, type TimelineState } from './timeline'

export type Phase = 'idle' | 'running' | 'done' | 'error'

export interface AnalysisState {
  phase: Phase
  gene: string
  timeline: TimelineState
  result: ResultData | null
  error: ErrorData | null
  /** Set when the result was loaded from a cached run instead of a live stream. */
  cachedAt: string | null
}

export const initialAnalysis: AnalysisState = {
  phase: 'idle', gene: '', timeline: initialTimeline, result: null, error: null, cachedAt: null,
}

export type AnalysisAction =
  | { type: 'start'; gene: string; useLlm: boolean }
  | { type: 'event'; event: StreamEvent }
  | { type: 'cached'; bundle: EvidenceBundle; tier: Tier; cachedAt: string }
  | { type: 'reset' }

export function analysisReducer(state: AnalysisState, action: AnalysisAction): AnalysisState {
  switch (action.type) {
    case 'start':
      return {
        phase: 'running', gene: action.gene, timeline: startTimeline(action.useLlm),
        result: null, error: null, cachedAt: null,
      }
    case 'event': {
      if (state.phase !== 'running') return state // a late event from a closed stream
      const { event } = action
      const timeline = reduceTimeline(state.timeline, event)
      if (event.type === 'result') return { ...state, timeline, phase: 'done', result: event.data }
      if (event.type === 'error') return { ...state, timeline, phase: 'error', error: event.data }
      return { ...state, timeline }
    }
    case 'cached':
      return {
        phase: 'done', gene: action.bundle.target_symbol, timeline: initialTimeline,
        result: { bundle: action.bundle, tier: action.tier, trace_id: null },
        error: null, cachedAt: action.cachedAt,
      }
    case 'reset':
      return initialAnalysis
  }
}
