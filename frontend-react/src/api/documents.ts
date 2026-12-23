import type {
  Chunk, ChunkOptions, DocumentRecord, EmbeddingMap, Repository, RepositoryDetail,
  SearchRequest, SearchResponse,
} from '../types/document'
import { API_BASE_URL, ApiError, apiRequest, fetchDownload, query, type Authorization } from './client'

const repositories = '/documents_repositories'
const documents = '/documents'

export const listRepositories = (auth: Authorization, signal?: AbortSignal) =>
  apiRequest<Repository[]>(repositories + '/', { auth, signal })
export const getRepository = (auth: Authorization, id: string, signal?: AbortSignal) =>
  apiRequest<RepositoryDetail>(`${repositories}/${id}`, { auth, signal })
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
export const fetchOriginal = (auth: Authorization, id: string, signal?: AbortSignal) =>
  fetchDownload(`${documents}/${id}/preview`, auth, signal)
export const getChunks = (auth: Authorization, id: string, options: { around?: string; start?: number }, signal?: AbortSignal) =>
  apiRequest<Chunk[]>(`${documents}/${id}/chunks` + query({ window: 5, ...options }), { auth, signal })

export function uploadDocuments(
  auth: Authorization,
  files: File[],
  repository: string,
  options: ChunkOptions,
  onProgress?: (progress: number[]) => void,
) {
  const form = new FormData()
  form.set('documents_repository_id', repository)
  files.forEach((file) => form.append('files', file))
  for (const [key, value] of Object.entries(options)) {
    if (value !== undefined) form.set(key, String(value))
  }

  return new Promise<DocumentRecord[]>((resolve, reject) => {
    let retried = false
    const send = (token: string | null) => {
      const request = new XMLHttpRequest()
      request.open('POST', API_BASE_URL + '/documents/upload')
      if (token) request.setRequestHeader('Authorization', `Bearer ${token}`)
      request.upload.onprogress = (event) => {
        if (!event.lengthComputable || !files.length) return
        const totalFileBytes = files.reduce((sum, file) => sum + file.size, 0)
        const multipartBytes = Math.max(0, event.total - totalFileBytes)
        const sentFileBytes = Math.max(0, Math.min(totalFileBytes, event.loaded - multipartBytes))
        let remaining = sentFileBytes
        onProgress?.(files.map((file) => {
          const sent = Math.max(0, Math.min(file.size, remaining))
          remaining -= file.size
          return file.size ? Math.floor(sent / file.size * 100) : 100
        }))
      }
      request.onerror = () => reject(new ApiError(0, 'Could not reach the document API. Check that the backend is running.'))
      request.onabort = () => reject(new ApiError(0, 'The upload was cancelled.'))
      request.onload = async () => {
        const payload = (() => {
          try { return JSON.parse(request.responseText) } catch { return null }
        })()
        if (request.status === 401 && auth && token && !retried) {
          retried = true
          try {
            const renewed = await auth.recover(token)
            if (renewed) {
              onProgress?.(files.map(() => 0))
              send(renewed)
              return
            }
          } catch { /* report the original unauthorized response below */ }
        }
        if (request.status >= 200 && request.status < 300) {
          onProgress?.(files.map(() => 100))
          if (Array.isArray(payload)) resolve(payload as DocumentRecord[])
          else reject(new ApiError(502, 'The API returned an invalid upload response.'))
          return
        }
        const detail = payload?.detail
        const message = typeof detail === 'string' ? detail
          : Array.isArray(detail) ? detail.map((item) => item?.msg).filter(Boolean).join(' ')
            : typeof detail?.message === 'string' ? detail.message : ''
        reject(new ApiError(request.status, message || `The document API returned HTTP ${request.status}.`))
      }
      request.send(form)
    }
    send(auth.token())
  })
}

export const searchDocuments = (auth: Authorization, body: SearchRequest, signal?: AbortSignal) =>
  apiRequest<SearchResponse>('/search/', { method: 'POST', auth, body, signal })
