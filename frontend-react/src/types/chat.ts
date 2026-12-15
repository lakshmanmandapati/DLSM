export type ChatMode = 'rag' | 'agent'

export interface ChatSession {
  id: string
  title: string
  documents_repository_id: string
  created_at: string
  updated_at: string
}

export interface Citation {
  number: number
  chunk_id: string
  document_id: string
  filename: string
  page_number: number | null
  score: number
  snippet: string
}

export interface AgentStep {
  tool: string
  args: Record<string, unknown>
  summary: string
}

export interface Confidence {
  level: 'high' | 'medium' | 'low'
  score: number
  retrieval: number
  coverage: number
  reasons: { code: string; value?: number }[]
}

export interface ChatMessage {
  id: string
  session_id: string
  role: string
  content: string
  citations: Citation[]
  steps: AgentStep[]
  confidence: Confidence | null
  mode: ChatMode | null
  model: string | null
  tokens_used: number | null
  latency: number | null
  created_at: string
}

export interface ChatRequest {
  message: string
  mode: ChatMode
  top_k?: number
  document_ids?: string[]
}

export interface ChatResponse {
  session_id: string
  user_message: ChatMessage
  assistant_message: ChatMessage
  citations: Citation[]
  mode: ChatMode
  model: string
  steps: AgentStep[]
  search_query: string | null
  confidence: Confidence | null
}

export interface ChatEvents {
  start: { title: string }
  query: { search_query: string; rewritten: boolean }
  step: AgentStep
  citations: { citations: Citation[] }
  token: { text: string }
  reset: Record<string, never>
  done: ChatResponse
}
