export interface LoginRequest {
  username: string
  password: string
}

export interface RegisterRequest {
  username: string
  password: string
}

export interface UserResponse {
  id: number
  username: string
  created_at: string
}

export interface LoginResponse {
  access_token: string
  token_type: 'bearer'
  expires_at: string
}
