import { STREAM_EVENT_NAMES, type StreamEvent } from './types'

export interface AnalyzeParams {
  gene: string
  disease?: string
  useLlm: boolean
}

/**
 * Open GET /api/analyze/stream and call `onEvent` for every server event. Returns a function
 * that closes the stream (call it on unmount or when starting another run).
 *
 * Two EventSource traps are handled here:
 *  - the server's own `error` event and a dropped connection both arrive as "error". Only the
 *    first is a MessageEvent with data; a dropped connection becomes a synthetic
 *    {code: "connection"} error.
 *  - EventSource reconnects by itself when the server closes the stream, which would re-run the
 *    analysis. The stream is closed as soon as `result` or `error` arrives.
 */
export function streamAnalysis(
  params: AnalyzeParams,
  onEvent: (event: StreamEvent) => void,
  eventSourceFactory: (url: string) => EventSource = (url) => new EventSource(url),
): () => void {
  const query = new URLSearchParams({ gene: params.gene, use_llm: String(params.useLlm) })
  if (params.disease?.trim()) query.set('disease', params.disease.trim())
  const source = eventSourceFactory(`/api/analyze/stream?${query.toString()}`)
  let closed = false

  const close = () => {
    closed = true
    source.close()
  }

  for (const name of STREAM_EVENT_NAMES) {
    source.addEventListener(name, (raw) => {
      if (closed) return
      const message = raw as MessageEvent<string>
      if (name === 'error' && typeof message.data !== 'string') {
        close()
        onEvent({
          type: 'error',
          data: { code: 'connection', message: 'Lost the connection to the API.' },
        })
        return
      }
      const event = { type: name, data: JSON.parse(message.data) } as StreamEvent
      if (name === 'result' || name === 'error') close()
      onEvent(event)
    })
  }
  return close
}
