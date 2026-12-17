export interface Repository {
  id: string
  name: string
  org_id: string
  created_at: string
  updated_at: string
}

interface RepositoryTopicSource {
  document_id: string
  chunk_id: string
  filename: string
  page_number: number | null
}

export interface RepositoryDetail extends Repository {
  document_count: number
  ready_count: number
}

export interface RepositoryInformation {
  document_count: number
  ready_count: number
  profiled_count: number
  partial_count: number
  unavailable_count: number
  unprofiled_count: number
  pages_reviewed: number
  total_pdf_pages: number
  blank_pdf_pages: number
  unreadable_pdf_pages: number
  active_count: number
  total_topics: number
  topics: Array<RepositoryTopicSource & {
    label: string
    summary: string
    document_count: number
    sources: RepositoryTopicSource[]
  }>
}

export interface DocumentProgress {
  stage?: string
  pages_done?: number
  total_pages?: number
  embedded?: number
  total?: number
  resume_at?: string
  reason?: string
}

export interface DocumentRecord {
  id: string
  documents_repository_id: string
  filename: string
  file_type: string
  file_size: number
  status: string
  version: number
  meta_data: {
    title?: string
    page_count?: number
    word_count?: number
    chunk_count?: number
    processing_seconds?: number
    chunk_strategy?: ChunkStrategy
    chunk_size?: number
    chunk_overlap?: number
    quarantined?: boolean
    progress?: DocumentProgress
    information_job?: {
      state: string
      reviewed: number
      available: boolean
    }
    [key: string]: unknown
  }
  error_message: string | null
  attempts: number
  created_at: string
  updated_at: string
}

export type ChunkStrategy = 'layout_recursive' | 'topic' | 'fixed_size' | 'sentence' | 'markdown'
export interface ChunkOptions {
  chunk_strategy?: ChunkStrategy
  chunk_size?: number
  chunk_overlap?: number
}

export interface Chunk {
  id: string
  chunk_index: number
  page_number: number | null
  content: string
}

export interface SearchRequest {
  query: string
  documents_repository_id?: string
  document_id?: string
  document_ids?: string[]
  top_k?: number
  min_score?: number
}

export interface SearchResult {
  chunk_id: string
  document_id: string
  filename: string
  page_number: number | null
  chunk_index: number
  content: string
  score: number
  meta_data: Record<string, unknown>
  match_type: string | null
  rerank_score: number | null
}

export interface SearchResponse {
  query: string
  results: SearchResult[]
  count: number
  took_seconds: number
}

export interface EmbeddingPoint {
  chunk_id: string
  document_id: string
  filename: string
  snippet: string
  x: number
  y: number
  z: number
}

export interface EmbeddingMap {
  points: EmbeddingPoint[]
  total: number
  truncated: boolean
  explained_variance: number[]
}
