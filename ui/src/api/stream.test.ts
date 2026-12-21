import { describe, expect, it } from 'vitest'
import { streamAnalysis } from './stream'
import type { StreamEvent } from './types'

class FakeEventSource {
  url: string
  closed = false
  private handlers = new Map<string, ((e: Event) => void)[]>()
  constructor(url: string) { this.url = url }
  addEventListener(name: string, fn: (e: Event) => void) {
    this.handlers.set(name, [...(this.handlers.get(name) ?? []), fn])
  }
  close() { this.closed = true }
  emit(name: string, data?: unknown) {
    const event = data === undefined ? new Event(name) : new MessageEvent(name, { data: JSON.stringify(data) })
    this.handlers.get(name)?.forEach((fn) => fn(event))
  }
}

function open(params = { gene: 'EGFR', useLlm: true } as { gene: string; useLlm: boolean; disease?: string }) {
  const events: StreamEvent[] = []
  let fake!: FakeEventSource
  const close = streamAnalysis(params, (e) => events.push(e), (url) => (fake = new FakeEventSource(url)) as unknown as EventSource)
  return { events, fake, close }
}

describe('streamAnalysis', () => {
  it('builds the query and passes events through typed', () => {
    const { events, fake } = open({ gene: 'EGFR', useLlm: false, disease: ' lung cancer ' })
    expect(fake.url).toBe('/api/analyze/stream?gene=EGFR&use_llm=false&disease=lung+cancer')
    fake.emit('run_start', { gene: 'EGFR', use_llm: false })
    expect(events).toEqual([{ type: 'run_start', data: { gene: 'EGFR', use_llm: false } }])
  })

  it('omits an empty disease', () => {
    expect(open().fake.url).toBe('/api/analyze/stream?gene=EGFR&use_llm=true')
  })

  it('closes the stream after result so EventSource never reconnects and re-runs', () => {
    const { events, fake } = open()
    fake.emit('result', { bundle: {}, tier: 'HIGH', trace_id: null })
    expect(fake.closed).toBe(true)
    expect(events.map((e) => e.type)).toEqual(['result'])
  })

  it('treats a server error event (with data) as the API error, and closes', () => {
    const { events, fake } = open()
    fake.emit('error', { code: 'gene_not_found', message: 'no such gene' })
    expect(fake.closed).toBe(true)
    expect(events).toEqual([{ type: 'error', data: { code: 'gene_not_found', message: 'no such gene' } }])
  })

  it('treats a dropped connection (error without data) as a connection error', () => {
    const { events, fake } = open()
    fake.emit('error')
    expect(fake.closed).toBe(true)
    expect(events).toHaveLength(1)
    expect(events[0]).toMatchObject({ type: 'error', data: { code: 'connection' } })
  })

  it('ignores events after it was closed by the caller', () => {
    const { events, fake, close } = open()
    close()
    fake.emit('step_start', { step: 'resolve', round: 1 })
    expect(events).toEqual([])
    expect(fake.closed).toBe(true)
  })
})
