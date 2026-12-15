import type { LoginResponse, UserResponse } from '../types/auth'
import { apiRequest, type Authorization } from './client'

export function register(username: string, password: string, confirmPassword: string) {
  return apiRequest<UserResponse>('/auth/signup', {
    method: 'POST', body: { username, password, confirm_password: confirmPassword },
  })
}

export function login(username: string, password: string) {
  return apiRequest<LoginResponse>('/auth/login', {
    method: 'POST', form: new URLSearchParams({ username, password }),
  })
}

export function refresh(refreshToken: string) {
  return apiRequest<LoginResponse>('/auth/refresh', {
    method: 'POST', body: { refresh_token: refreshToken },
  })
}

export function logout(session: LoginResponse, signal: AbortSignal) {
  return apiRequest<void>('/auth/logout', {
    method: 'POST', token: session.access_token, body: { refresh_token: session.refresh_token }, signal,
  })
}

export function getCurrentUser(auth: Authorization, signal?: AbortSignal) {
  return apiRequest<UserResponse>('/users/me', { auth, signal })
}
