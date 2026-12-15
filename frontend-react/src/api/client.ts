export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '/api/v1').replace(/\/+$/, '')

export interface Authorization {
  token: () => string | null
  recover: (rejected: string) => Promise<string | null>
}

export class ApiError extends Error {
  readonly status: number
  readonly detail: string

  constructor(status: number, detail: string) {
    super(detail)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
  }
}

export function errorMessage(error: unknown) {
  return error instanceof ApiError ? error.detail : 'The request could not be completed. Please try again.'
}

export interface ApiRequestOptions {
  method?: 'POST' | 'PATCH' | 'DELETE'
  auth?: Authorization
  token?: string
  body?: unknown
  form?: FormData | URLSearchParams
  signal?: AbortSignal
}

export function query(parameters: Record<string, string | number | boolean | null | undefined>) {
  const entries = Object.entries(parameters).filter((entry) => entry[1] != null && entry[1] !== '')
  return entries.length ? '?' + new URLSearchParams(entries.map(([key, value]) => [key, String(value)])) : ''
}

export async function fetchApiResponse(path: string, options: ApiRequestOptions = {}): Promise<Response> {
  const { auth, method = 'GET', body, form, signal } = options
  async function send(token: string | null | undefined) {
    signal?.throwIfAborted()
    const headers = new Headers()
    if (token) headers.set('Authorization', `Bearer ${token}`)
    if (body !== undefined) headers.set('Content-Type', 'application/json')
    try {
      return await fetch(API_BASE_URL + path, { method, headers, body: form ?? JSON.stringify(body), signal })
    } catch (error) {
      if (signal?.aborted) throw error
      throw new ApiError(0, 'Could not reach the document API. Check that the backend is running.')
    }
  }

  const token = auth?.token() ?? options.token
  let response = await send(token)
  if (response.status === 401 && auth && token && !signal?.aborted) {
    const renewed = await auth.recover(token)
    if (renewed) response = await send(renewed)
  }
  if (response.ok) return response

  const payload = await response.json().catch(() => null)
  const detail = payload?.detail
  const message = typeof detail === 'string' ? detail
    : Array.isArray(detail) ? detail.map((item) => item?.msg).filter(Boolean).join(' ')
      : typeof detail?.message === 'string' ? detail.message : ''
  throw new ApiError(response.status, message || `The document API returned HTTP ${response.status}.`)
}

export async function apiRequest<T>(path: string, options?: ApiRequestOptions): Promise<T> {
  const response = await fetchApiResponse(path, options)
  if (response.status === 204) return undefined as T
  try {
    return await response.json() as T
  } catch (error) {
    if (options?.signal?.aborted) throw error
    throw new ApiError(502, 'The API returned an invalid response. Check the API base URL and proxy configuration.')
  }
}

export async function fetchDownload(path: string, auth: Authorization, signal?: AbortSignal) {
  return (await fetchApiResponse(path, { auth, signal })).blob()
}

export function downloadFile(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 30_000)
}
