import type {
  DocumentDetail,
  DocumentAnswerResponse,
  DocumentFileType,
  DocumentSummary,
  ExtractedPagesResponse,
  ProcessingStatusResponse,
  UploadResult,
} from '../types/document'
import { apiRequest } from './client'

export interface ListDocumentsParams {
  fileType?: DocumentFileType
  limit?: number
  signal?: AbortSignal
}

export function askDocuments(
  token: string,
  question: string,
): Promise<DocumentAnswerResponse> {
  return apiRequest<DocumentAnswerResponse>('/documents/ask', {
    method: 'POST',
    token,
    body: { question },
  })
}

export function listDocuments(
  token: string,
  params: ListDocumentsParams = {},
): Promise<DocumentSummary[]> {
  const searchParams = new URLSearchParams()
  if (params.fileType) {
    searchParams.set('file_type', params.fileType)
  }
  if (params.limit !== undefined) {
    searchParams.set('limit', String(params.limit))
  }
  const query = searchParams.toString()
  return apiRequest<DocumentSummary[]>(
    `/documents${query ? `?${query}` : ''}`,
    { token, signal: params.signal },
  )
}

export function inspectDocument(
  token: string,
  documentId: number,
  signal?: AbortSignal,
): Promise<DocumentDetail> {
  return apiRequest<DocumentDetail>(`/documents/${documentId}`, {
    token,
    signal,
  })
}

export function getProcessingStatus(
  token: string,
  documentId: number,
  signal?: AbortSignal,
): Promise<ProcessingStatusResponse> {
  return apiRequest<ProcessingStatusResponse>(
    `/documents/${documentId}/processing-status`,
    { token, signal },
  )
}

export function getExtractedPages(
  token: string,
  documentId: number,
  options: { limit?: number; offset?: number; signal?: AbortSignal } = {},
): Promise<ExtractedPagesResponse> {
  const searchParams = new URLSearchParams({
    limit: String(options.limit ?? 50),
    offset: String(options.offset ?? 0),
  })
  return apiRequest<ExtractedPagesResponse>(
    `/documents/${documentId}/pages?${searchParams.toString()}`,
    { token, signal: options.signal },
  )
}

export function uploadDocument(
  token: string,
  file: File,
  signal?: AbortSignal,
): Promise<UploadResult> {
  const formData = new FormData()
  formData.append('file', file)
  return apiRequest<UploadResult>('/documents/upload', {
    method: 'POST',
    token,
    formData,
    signal,
  })
}
