import type {
  LoginRequest,
  LoginResponse,
  RegisterRequest,
  UserResponse,
} from '../types/auth'
import { apiRequest } from './client'

export function register(payload: RegisterRequest): Promise<UserResponse> {
  return apiRequest<UserResponse>('/auth/register', {
    method: 'POST',
    body: payload,
  })
}

export function login(payload: LoginRequest): Promise<LoginResponse> {
  return apiRequest<LoginResponse>('/auth/login', {
    method: 'POST',
    body: payload,
  })
}

export function logout(token: string): Promise<void> {
  return apiRequest<void>('/auth/logout', {
    method: 'POST',
    token,
    skipUnauthorizedHandler: true,
  })
}

export function getCurrentUser(
  token: string,
  options: { skipUnauthorizedHandler?: boolean } = {},
): Promise<UserResponse> {
  return apiRequest<UserResponse>('/auth/me', {
    token,
    skipUnauthorizedHandler: options.skipUnauthorizedHandler,
  })
}
