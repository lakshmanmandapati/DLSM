export type DocumentFileType = 'TXT' | 'PDF' | 'CSV' | 'MD'

export type DocumentStatus = 'available' | 'archived' | 'processing'

export type ProcessingStatus =
  | 'not_queued'
  | 'pending'
  | 'running'
  | 'completed'
  | 'failed'

export type ExtractedPageStatus = 'extracted' | 'ocr_extracted' | 'unreadable'

export interface DocumentSummary {
  id: number
  owner_document_number: number
  name: string
  file_type: DocumentFileType
  file_size: number
  sha256: string | null
  imported_at: string
  status: DocumentStatus
  page_count: number | null
  collection_id: number | null
  collection_name: string | null
  description: string | null
}

export interface DocumentVersion {
  id: number
  document_id: number
  version_number: number
  file_size: number
  sha256: string | null
  imported_at: string
  page_count: number | null
}

export interface DocumentDetail extends DocumentSummary {
  versions: DocumentVersion[]
  preview: string | null
  preview_message: string | null
  preview_truncated: boolean
}

export interface ProcessingStatusResponse {
  document_id: number
  version_number: number | null
  status: ProcessingStatus
  attempt_count: number
  created_at: string | null
  started_at: string | null
  completed_at: string | null
  error_summary: string | null
}

export interface ExtractedPageResponse {
  page_number: number
  extracted_text: string | null
  status: ExtractedPageStatus
  error_summary: string | null
}

export interface ExtractedPagesResponse {
  document_id: number
  version_number: number | null
  total: number
  offset: number
  limit: number
  pages: ExtractedPageResponse[]
}

export interface UploadResult {
  status: 'imported'
  message: string
  document: DocumentSummary
}

export interface DocumentAnswerSource {
  document_id: number
  document_name: string
  page_number: number
  passage: string
}

export interface DocumentAnswerResponse {
  answer: string | null
  insufficient_evidence: boolean
  sources: DocumentAnswerSource[]
}

export interface ApiErrorPayload {
  detail?: string
}
