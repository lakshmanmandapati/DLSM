import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import * as api from '../api/auth'
import { ApiError, errorMessage, type Authorization } from '../api/client'
import type { LoginResponse, UserResponse } from '../types/auth'
import { AuthContext } from './auth-context'

const storageKey = 'document-library.session'
const expired = 'Your session expired or was revoked. Please sign in again.'

function readSession(): LoginResponse | null {
  try {
    const stored = JSON.parse(sessionStorage.getItem(storageKey) ?? 'null')
    return typeof stored?.access_token === 'string' && typeof stored?.refresh_token === 'string' ? stored : null
  } catch {
    return null
  }
}

function storeSession(session: LoginResponse | null) {
  try {
    if (session) sessionStorage.setItem(storageKey, JSON.stringify(session))
    else sessionStorage.removeItem(storageKey)
    sessionStorage.removeItem('document_library_access_token')
  } catch {
    // Authentication is still usable in memory when browser storage is unavailable.
  }
}

function createSession(initial: LoginResponse, onExpired: () => void) {
  let pair: LoginResponse | null = initial
  let rotation: Promise<string | null> | null = null
  const authorization: Authorization = {
    token: () => pair?.access_token ?? null,
    async recover(rejected) {
      if (!pair) return null
      if (pair.access_token !== rejected) return pair.access_token
      if (!rotation) {
        rotation = api.refresh(pair.refresh_token).then((renewed) => {
          if (!pair) return null
          pair = renewed
          storeSession(pair)
          return pair.access_token
        }).catch((error: unknown) => {
          if (error instanceof ApiError && [400, 401, 403].includes(error.status)) {
            if (pair) onExpired()
            return null
          }
          throw error
        }).finally(() => { rotation = null })
      }
      return rotation
    },
  }
  return { authorization, getPair: () => pair, close: () => { pair = null } }
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [initial] = useState(readSession)
  const [isInitializing, setInitializing] = useState(Boolean(initial))
  const [user, setUser] = useState<UserResponse | null>(null)
  const [authorization, setAuthorization] = useState<Authorization | null>(null)
  const [sessionMessage, setSessionMessage] = useState<string | null>(null)
  const session = useRef<ReturnType<typeof createSession> | null>(null)

  const clear = useCallback((message: string) => {
    session.current?.close()
    session.current = null
    storeSession(null)
    setInitializing(false)
    setUser(null)
    setAuthorization(null)
    setSessionMessage(message)
  }, [])

  useEffect(() => {
    if (!initial) return
    const controller = new AbortController()
    const restored = session.current ?? createSession(initial, () => clear(expired))
    session.current = restored
    async function restore() {
      if (controller.signal.aborted) return
      try {
        const account = await api.getCurrentUser(restored.authorization, controller.signal)
        if (controller.signal.aborted || session.current !== restored) return
        setAuthorization(restored.authorization)
        setUser(account)
        setInitializing(false)
      } catch (error) {
        if (controller.signal.aborted || session.current !== restored) return
        if (error instanceof ApiError && error.status >= 400 && error.status < 500 && error.status !== 429) {
          clear(error.detail)
          return
        }
        setInitializing(false)
        setSessionMessage(errorMessage(error))
      }
    }
    queueMicrotask(() => void restore())
    return () => controller.abort()
  }, [clear, initial])

  async function login(username: string, password: string) {
    const pair = await api.login(username, password)
    const next = createSession(pair, () => clear(expired))
    const account = await api.getCurrentUser(next.authorization)
    session.current?.close()
    session.current = next
    storeSession(next.getPair())
    setUser(account)
    setAuthorization(next.authorization)
  }

  async function register(username: string, password: string, confirmation: string) {
    await api.register(username, password, confirmation)
    await login(username, password)
  }

  async function logout() {
    const active = session.current
    const pair = active?.getPair()
    let message = 'You have been signed out.'
    try {
      if (pair) await api.logout(pair, AbortSignal.timeout(8000))
    } catch {
      message = 'Signed out in this browser. The server could not confirm session revocation.'
    } finally {
      if (session.current === active) clear(message)
    }
  }

  return <AuthContext.Provider value={{
    authorization, user, isAuthenticated: Boolean(user && authorization), isInitializing,
    sessionMessage, login, register, logout, clearMessages: () => setSessionMessage(null),
  }}>{children}</AuthContext.Provider>
}
