import type {
  ResearchAction, ResearchEvents, ResearchPage, ResearchRequest, ResearchRun, SourceWindow,
} from '../types/research'
import { apiRequest } from './client'

const collection = '/documents/research'
const path = (run: string) => `${collection}/${encodeURIComponent(run)}`

export function submitResearch(token: string, body: ResearchRequest, key: string, signal: AbortSignal) {
  return apiRequest<ResearchRun>(collection, {
    token, method: 'POST', body, idempotencyKey: key, signal,
  })
}

export function getResearch(token: string, run: string, signal: AbortSignal) {
  return apiRequest<ResearchRun>(path(run), { token, signal })
}

export function getResearchEvents(token: string, run: string, after: number, signal: AbortSignal) {
  return apiRequest<ResearchEvents>(`${path(run)}/events?after=${after}`, { token, signal })
}

export function getResearchResult(token: string, run: string, page: number, signal: AbortSignal) {
  return apiRequest<ResearchPage>(`${path(run)}/results?page=${page}`, { token, signal })
}

export function commandResearch(
  token: string, run: ResearchRun, action: ResearchAction, signal: AbortSignal,
) {
  return apiRequest<ResearchRun>(`${path(run.run_id)}/${action}`, {
    token, method: 'POST', body: { revision: run.revision }, signal,
  })
}

export function getResearchCitation(
  token: string, run: string, page: number, evidence: string, offset: number | null, signal: AbortSignal,
) {
  const query = new URLSearchParams({ page: String(page) })
  if (offset !== null) query.set('offset', String(offset))
  return apiRequest<SourceWindow>(`${path(run)}/citations/${encodeURIComponent(evidence)}?${query}`, { token, signal })
}

export function getVersionPage(
  token: string, document: string, version: string, page: string, offset: number, signal: AbortSignal,
) {
  const segments = [document, version, page].map(encodeURIComponent)
  return apiRequest<SourceWindow>(
    `/documents/${segments[0]}/versions/${segments[1]}/pages/${segments[2]}?offset=${offset}`, { token, signal },
  )
}
