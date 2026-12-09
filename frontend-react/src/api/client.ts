const DEFAULT_API_BASE_URL = '/api'

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? DEFAULT_API_BASE_URL
).replace(/\/+$/, '')

type UnauthorizedHandler = () => void

let unauthorizedHandler: UnauthorizedHandler | null = null

export function setUnauthorizedHandler(
  handler: UnauthorizedHandler | null,
): void {
  unauthorizedHandler = handler
}

export class ApiError extends Error {
  readonly status: number
  readonly detail: string
  readonly code?: string
  readonly retryAfter?: number

  constructor(status: number, detail: string, code?: string, retryAfter?: number) {
    super(detail)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
    this.code = code
    this.retryAfter = retryAfter
  }
}

export interface ApiRequestOptions {
  method?: 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE'
  token?: string | null
  body?: unknown
  formData?: FormData
  signal?: AbortSignal
  skipUnauthorizedHandler?: boolean
  idempotencyKey?: string
}

interface ValidationErrorItem {
  msg?: unknown
}

function extractErrorDetail(payload: unknown): string | null {
  if (!payload || typeof payload !== 'object') {
    return null
  }
  const detail = (payload as { detail?: unknown }).detail
  if (typeof detail === 'string' && detail.trim()) {
    return detail
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const messages = detail
      .map((item) => {
        if (!item || typeof item !== 'object') {
          return null
        }
        const rawMessage = (item as ValidationErrorItem).msg
        if (typeof rawMessage !== 'string' || !rawMessage.trim()) {
          return null
        }
        return rawMessage.replace(/^Value error,\s*/i, '').trim()
      })
      .filter((message): message is string => Boolean(message))

    if (messages.length > 0) {
      return messages.join(' ')
    }
  }
  return null
}

export async function apiRequest<T>(
  path: string,
  options: ApiRequestOptions = {},
): Promise<T> {
  const {
    method = 'GET',
    token,
    body,
    formData,
    signal,
    skipUnauthorizedHandler = false,
    idempotencyKey,
  } = options
  const headers = new Headers()
  if (idempotencyKey) {
    headers.set('Idempotency-Key', idempotencyKey)
  }

  if (token) {
    headers.set('Authorization', `Bearer ${token}`)
  }

  let requestBody: BodyInit | undefined
  if (formData) {
    requestBody = formData
  } else if (body !== undefined) {
    headers.set('Content-Type', 'application/json')
    requestBody = JSON.stringify(body)
  }

  let response: Response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      method,
      headers,
      body: requestBody,
      signal,
    })
  } catch {
    throw new ApiError(
      0,
      'Could not reach the document API. Check that the backend server is running.',
    )
  }

  if (!response.ok) {
    let detail = 'The document API request failed.'
    let code: string | undefined
    try {
      const payload: unknown = await response.json()
      const parsedDetail = extractErrorDetail(payload)
      if (parsedDetail) {
        detail = parsedDetail
      } else if (payload && typeof payload === 'object' && 'detail' in payload) {
        const problem = payload.detail
        if (problem && typeof problem === 'object' && 'message' in problem
          && typeof problem.message === 'string') {
          detail = problem.message
          if ('code' in problem && typeof problem.code === 'string') code = problem.code
        }
      }
    } catch {
      // Non-JSON error response; retain fallback message.
    }

    if (
      response.status === 401 &&
      Boolean(token) &&
      !skipUnauthorizedHandler &&
      unauthorizedHandler
    ) {
      unauthorizedHandler()
    }

    const retryHeader = Number(response.headers.get('Retry-After'))
    throw new ApiError(response.status, detail, code, retryHeader > 0 ? retryHeader : undefined)
  }

  if (response.status === 204) {
    return undefined as T
  }

  return (await response.json()) as T
}
