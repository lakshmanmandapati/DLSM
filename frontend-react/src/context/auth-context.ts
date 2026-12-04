import { createContext } from 'react'
import type { UserResponse } from '../types/auth'

export interface AuthContextValue {
  accessToken: string | null
  user: UserResponse | null
  isAuthenticated: boolean
  isInitializing: boolean
  authError: string | null
  sessionMessage: string | null
  login: (username: string, password: string) => Promise<void>
  register: (username: string, password: string) => Promise<void>
  logout: () => Promise<void>
  clearSession: (message?: string) => void
  clearMessages: () => void
}

export const AuthContext = createContext<AuthContextValue | null>(null)
