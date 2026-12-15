import { ApiError, apiRequest, fetchApiResponse, fetchDownload, query, type Authorization } from './client'
import type { ChatEvents, ChatMessage, ChatRequest, ChatResponse, ChatSession } from '../types/chat'

const sessions = '/chat/sessions'
const messages = (id: string) => `${sessions}/${id}/messages`

export const listSessions = (auth: Authorization, repository: string, signal?: AbortSignal) =>
  apiRequest<ChatSession[]>(sessions + query({ documents_repository_id: repository }), { auth, signal })
export const createSession = (auth: Authorization, repository: string, title?: string) =>
  apiRequest<ChatSession>(sessions, { auth, method: 'POST', body: { documents_repository_id: repository, title } })
export const renameSession = (auth: Authorization, id: string, title: string) =>
  apiRequest<ChatSession>(`${sessions}/${id}`, { auth, method: 'PATCH', body: { title } })
export const deleteSession = (auth: Authorization, id: string) =>
  apiRequest<void>(`${sessions}/${id}`, { auth, method: 'DELETE' })
export const listMessages = (auth: Authorization, id: string, signal?: AbortSignal) =>
  apiRequest<ChatMessage[]>(messages(id), { auth, signal })
export const exportSession = (auth: Authorization, id: string) =>
  fetchDownload(`${sessions}/${id}/export`, auth)
export const ask = (auth: Authorization, id: string, body: ChatRequest, signal: AbortSignal) =>
  apiRequest<ChatResponse>(messages(id), { method: 'POST', auth, body, signal })
export const submitFeedback = (auth: Authorization, id: string, rating: number, comment: string) =>
  apiRequest<{ status: string; rating: number }>(`/chat/messages/${id}/feedback`, {
    auth, method: 'POST', body: { rating, comment: comment || null },
  })

export async function streamAnswer(
  auth: Authorization, id: string, body: ChatRequest, signal: AbortSignal,
  handlers: { [Event in keyof ChatEvents]?: (data: ChatEvents[Event]) => void },
): Promise<ChatResponse> {
  const response = await fetchApiResponse(messages(id) + '/stream', { method: 'POST', auth, body, signal })
  if (!response.body || !response.headers.get('Content-Type')?.includes('text/event-stream')) {
    throw new ApiError(502, 'The server did not return an answer stream.')
  }
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  function dispatch(frame: string) {
    let event = ''
    const data: string[] = []
    for (const line of frame.split(/\r?\n/)) {
      if (line.startsWith('event:')) event = line.slice(6).trim()
      if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''))
    }
    if (!event || !data.length) return
    const payload = JSON.parse(data.join('\n'))
    if (event === 'error') throw new ApiError(502, payload.detail || 'The server could not finish the answer.')
    if (event === 'done') return payload as ChatResponse
    if (Object.hasOwn(handlers, event)) handlers[event as keyof ChatEvents]?.(payload as never)
  }

  try {
    while (true) {
      const { done, value } = await reader.read()
      buffer += decoder.decode(value, { stream: !done })
      let boundary = /\r?\n\r?\n/.exec(buffer)
      while (boundary) {
        const result = dispatch(buffer.slice(0, boundary.index))
        if (result) return result
        buffer = buffer.slice(boundary.index + boundary[0].length)
        boundary = /\r?\n\r?\n/.exec(buffer)
      }
      if (done) {
        const result = dispatch(buffer)
        if (result) return result
        throw new ApiError(502, 'The answer stream was interrupted. The transcript has been refreshed.')
      }
    }
  } finally {
    void reader.cancel().catch(() => {})
  }
}
