import { apiRequest, query, type Authorization } from './client'
import type { Confidence } from '../types/chat'

export type ShareKind = 'documents_repository' | 'session' | 'message'
export const shareLabels: Record<ShareKind, string> = { documents_repository: 'Repository', session: 'Conversation', message: 'Answer' }

export interface ShareLink {
  id: string
  kind: ShareKind
  target_id: string | null
  token_prefix: string
  status: string
  created_at: string
  expires_at: string | null
  revoked_at: string | null
  view_count: number
  last_viewed_at: string | null
}

export interface PublicShare {
  kind: ShareKind
  title: string
  created_at: string | null
  expires_at: string | null
  documents: { filename: string; file_type: string; page_count: number | null; word_count: number | null; created_at: string | null }[]
  messages: {
    role: string
    content: string
    mode: string | null
    confidence: Confidence | null
    created_at: string | null
    citations: { number: number | null; filename: string | null; page_number: number | null; snippet: string | null }[]
  }[]
}

export const listShares = (auth: Authorization, filter: { kind?: ShareKind; target_id?: string } = {}, signal?: AbortSignal) =>
  apiRequest<ShareLink[]>('/shares' + query(filter), { auth, signal })
export const createShare = (auth: Authorization, kind: ShareKind, target_id: string, expires_in_days: number | null) =>
  apiRequest<ShareLink & { path: string; token: string }>('/shares', {
    auth, method: 'POST', body: { kind, target_id, expires_in_days },
  })
export const revokeShare = (auth: Authorization, id: string) =>
  apiRequest<void>(`/shares/${id}`, { auth, method: 'DELETE' })
export const getPublicShare = (token: string, signal?: AbortSignal) =>
  apiRequest<PublicShare>(`/public/shares/${encodeURIComponent(token)}`, { signal })
