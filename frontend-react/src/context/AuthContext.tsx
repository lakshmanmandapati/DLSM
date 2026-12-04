import {
  useCallback,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react'
import {
  getCurrentUser,
  login as loginApi,
  logout as logoutApi,
  register as registerApi,
} from '../api/auth'
import { ApiError, setUnauthorizedHandler } from '../api/client'
import type { UserResponse } from '../types/auth'
import { AuthContext, type AuthContextValue } from './auth-context'

const TOKEN_STORAGE_KEY = 'document_library_access_token'
const SESSION_EXPIRED_MESSAGE =
  'Your session expired or was revoked. Please sign in again.'

export function AuthProvider({ children }: { children: ReactNode }) {
  const [accessToken, setAccessToken] = useState<string | null>(() =>
    sessionStorage.getItem(TOKEN_STORAGE_KEY),
  )
  const [user, setUser] = useState<UserResponse | null>(null)
  const [checkedToken, setCheckedToken] = useState<string | null>(null)
  const [authError, setAuthError] = useState<string | null>(null)
  const [sessionMessage, setSessionMessage] = useState<string | null>(null)

  const clearSession = useCallback((message?: string) => {
    sessionStorage.removeItem(TOKEN_STORAGE_KEY)
    setAccessToken(null)
    setUser(null)
    setCheckedToken(null)
    setAuthError(null)
    setSessionMessage(message ?? null)
  }, [])

  const clearMessages = useCallback(() => {
    setAuthError(null)
    setSessionMessage(null)
  }, [])

  useEffect(() => {
    setUnauthorizedHandler(() => {
      clearSession(SESSION_EXPIRED_MESSAGE)
    })
    return () => {
      setUnauthorizedHandler(null)
    }
  }, [clearSession])

  useEffect(() => {
    if (!accessToken || checkedToken === accessToken) {
      return
    }

    let cancelled = false
    getCurrentUser(accessToken, { skipUnauthorizedHandler: true })
      .then((account) => {
        if (!cancelled) {
          setUser(account)
          setCheckedToken(accessToken)
          setAuthError(null)
        }
      })
      .catch((error: unknown) => {
        if (cancelled) {
          return
        }
        if (error instanceof ApiError && error.status === 401) {
          clearSession(SESSION_EXPIRED_MESSAGE)
        } else {
          // Backend unreachable or temporary 5xx during startup: clear unverified
          // session state rather than leaving an unverified token active.
          clearSession(
            error instanceof ApiError
              ? error.detail
              : 'Could not verify your session. Please sign in again.',
          )
        }
      })

    return () => {
      cancelled = true
    }
  }, [accessToken, checkedToken, clearSession])

  const login = useCallback(async (username: string, password: string) => {
    setAuthError(null)
    setSessionMessage(null)
    try {
      const session = await loginApi({ username, password })
      const account = await getCurrentUser(session.access_token, {
        skipUnauthorizedHandler: true,
      })
      sessionStorage.setItem(TOKEN_STORAGE_KEY, session.access_token)
      setCheckedToken(session.access_token)
      setUser(account)
      setAccessToken(session.access_token)
    } catch (error) {
      const message =
        error instanceof ApiError
          ? error.detail
          : 'Unable to sign in right now.'
      setAuthError(message)
      throw error
    }
  }, [])

  const register = useCallback(
    async (username: string, password: string) => {
      setAuthError(null)
      setSessionMessage(null)
      try {
        await registerApi({ username, password })
      } catch (error) {
        const message =
          error instanceof ApiError
            ? error.detail
            : 'Unable to create your account right now.'
        setAuthError(message)
        throw error
      }
      await login(username, password)
    },
    [login],
  )

  const logout = useCallback(async () => {
    const token = accessToken
    let message = 'You have been signed out.'
    if (token) {
      try {
        await logoutApi(token)
      } catch {
        message =
          'Signed out locally; the API session may already have expired.'
      }
    }
    clearSession(message)
  }, [accessToken, clearSession])

  const isInitializing = Boolean(accessToken && checkedToken !== accessToken)

  const value = useMemo<AuthContextValue>(
    () => ({
      accessToken,
      user,
      isAuthenticated: Boolean(accessToken && user),
      isInitializing,
      authError,
      sessionMessage,
      login,
      register,
      logout,
      clearSession,
      clearMessages,
    }),
    [
      accessToken,
      user,
      isInitializing,
      authError,
      sessionMessage,
      login,
      register,
      logout,
      clearSession,
      clearMessages,
    ],
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}
