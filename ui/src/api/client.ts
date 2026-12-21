import type { EvalReport, EvidenceBundle, GeneSummary, Health, ResultListItem } from './types'

/** An API error in the single shape {"error": {"code", "message"}}, or a network failure. */
export class ApiError extends Error {
  readonly code: string
  readonly status: number

  constructor(code: string, message: string, status = 0) {
    super(message)
    this.name = 'ApiError'
    this.code = code
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, init)
  } catch {
    throw new ApiError('network', 'Cannot reach the API. Is it running (make api)?')
  }
  if (!response.ok) {
    let code = 'internal'
    let message = `Request failed (${response.status})`
    try {
      const body = (await response.json()) as { error?: { code?: string; message?: string } }
      code = body.error?.code ?? code
      message = body.error?.message ?? message
    } catch {
      // not JSON (for example a proxy error page); keep the generic message
    }
    throw new ApiError(code, message, response.status)
  }
  return (await response.json()) as T
}

export const getHealth = () => request<Health>('/api/health')
export const getResults = () => request<ResultListItem[]>('/api/results')
export const getResult = (gene: string) =>
  request<EvidenceBundle>(`/api/results/${encodeURIComponent(gene)}`)
export const getLatestEval = () => request<EvalReport>('/api/evals/latest')

export const compareGenes = (genes: string[], useLlm = false) =>
  request<{ results: GeneSummary[] }>('/api/compare', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ genes, use_llm: useLlm }),
  }).then((r) => r.results)
