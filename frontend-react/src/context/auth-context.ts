import { createContext } from 'react'
import type { Authorization } from '../api/client'
import type { UserResponse } from '../types/auth'

export interface AuthContextValue {
  authorization: Authorization | null
  user: UserResponse | null
  isAuthenticated: boolean
  isInitializing: boolean
  sessionMessage: string | null
  login: (username: string, password: string) => Promise<void>
  register: (username: string, password: string, confirmPassword: string) => Promise<void>
  logout: () => Promise<void>
  clearMessages: () => void
}

export const AuthContext = createContext<AuthContextValue | null>(null)
