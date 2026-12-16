import type {
  Chunk, ChunkOptions, DocumentRecord, EmbeddingMap, Repository, RepositoryDetail, RepositoryInformation,
  SearchRequest, SearchResponse,
} from '../types/document'
import { apiRequest, fetchDownload, query, type Authorization } from './client'

const repositories = '/documents_repositories'
const documents = '/documents'

export const listRepositories = (auth: Authorization, signal?: AbortSignal) =>
  apiRequest<Repository[]>(repositories + '/', { auth, signal })
export const getRepository = (auth: Authorization, id: string, signal?: AbortSignal) =>
  apiRequest<RepositoryDetail>(`${repositories}/${id}`, { auth, signal })
export const getRepositoryInformation = (auth: Authorization, id: string, offset: number, limit: number, signal?: AbortSignal) =>
  apiRequest<RepositoryInformation>(`${repositories}/${id}/information` + query({ offset, limit }), { auth, signal })
export const saveRepository = (auth: Authorization, id: string | null, name: string) =>
  apiRequest<Repository>(id ? `${repositories}/${id}` : repositories + '/', {
    method: id ? 'PATCH' : 'POST', auth, body: { name },
  })
export const deleteRepository = (auth: Authorization, id: string) =>
  apiRequest<void>(`${repositories}/${id}`, { method: 'DELETE', auth })
export const getEmbeddingMap = (auth: Authorization, id: string, signal?: AbortSignal) =>
  apiRequest<EmbeddingMap>(`${repositories}/${id}/embedding-map`, { auth, signal })

export const listDocuments = (auth: Authorization, repository: string, signal?: AbortSignal) =>
  apiRequest<DocumentRecord[]>(documents + '/' + query({ documents_repository_id: repository }), { auth, signal })
export const getDocument = (auth: Authorization, id: string, signal?: AbortSignal) =>
  apiRequest<DocumentRecord>(`${documents}/${id}`, { auth, signal })
export const renameDocument = (auth: Authorization, id: string, filename: string) =>
  apiRequest<DocumentRecord>(`${documents}/${id}`, { method: 'PATCH', auth, body: { filename } })
export const deleteDocument = (auth: Authorization, id: string) =>
  apiRequest<void>(`${documents}/${id}`, { method: 'DELETE', auth })
export const reindexDocument = (auth: Authorization, id: string, options: ChunkOptions) =>
  apiRequest<DocumentRecord>(`${documents}/${id}/reindex`, { method: 'POST', auth, body: options })
export const analyzeDocumentInformation = (auth: Authorization, id: string) =>
  apiRequest<DocumentRecord>(`${documents}/${id}/information`, { method: 'POST', auth })
export const fetchOriginal = (auth: Authorization, id: string, signal?: AbortSignal) =>
  fetchDownload(`${documents}/${id}/preview`, auth, signal)
export const getChunks = (auth: Authorization, id: string, options: { around?: string; start?: number }, signal?: AbortSignal) =>
  apiRequest<Chunk[]>(`${documents}/${id}/chunks` + query({ window: 5, ...options }), { auth, signal })

export function uploadDocuments(auth: Authorization, files: File[], repository: string, options: ChunkOptions, signal?: AbortSignal) {
  const form = new FormData()
  form.set('documents_repository_id', repository)
  files.forEach((file) => form.append('files', file))
  for (const [key, value] of Object.entries(options)) {
    if (value !== undefined) form.set(key, String(value))
  }
  return apiRequest<DocumentRecord[]>('/documents/upload', { method: 'POST', auth, form, signal })
}

export const searchDocuments = (auth: Authorization, body: SearchRequest, signal?: AbortSignal) =>
  apiRequest<SearchResponse>('/search/', { method: 'POST', auth, body, signal })
