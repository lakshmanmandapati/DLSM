import { useState, type FormEvent } from 'react'
import { BookOpen, Eye, EyeOff, Loader2, Lock, User } from 'lucide-react'
import { Navigate, useLocation, useNavigate } from 'react-router-dom'
import { ApiError } from '../api/client'
import { useAuth } from '../context/useAuth'

const USERNAME_PATTERN = /^[a-z0-9._-]{3,64}$/

interface RedirectState {
  from?: {
    pathname?: string
    search?: string
    hash?: string
  }
}

function getSafeRedirectTarget(state: unknown): string {
  if (!state || typeof state !== 'object') {
    return '/'
  }
  const from = (state as RedirectState).from
  if (!from || typeof from.pathname !== 'string') {
    return '/'
  }
  if (!from.pathname.startsWith('/') || from.pathname.startsWith('/login')) {
    return '/'
  }
  return `${from.pathname}${from.search ?? ''}${from.hash ?? ''}`
}

export function LoginPage() {
  const [mode, setMode] = useState<'login' | 'register'>('login')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [showConfirmPassword, setShowConfirmPassword] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)

  const {
    isAuthenticated,
    isInitializing,
    sessionMessage,
    login,
    register,
    clearMessages,
  } = useAuth()
  const navigate = useNavigate()
  const location = useLocation()
  const destination = getSafeRedirectTarget(location.state)

  if (isInitializing) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center bg-slate-50 px-4 text-slate-600">
        <Loader2 className="h-8 w-8 animate-spin text-indigo-600" />
        <p className="mt-3 text-sm font-medium">Checking your session...</p>
      </div>
    )
  }

  if (isAuthenticated) {
    return <Navigate to={destination} replace />
  }

  function switchMode(nextMode: 'login' | 'register') {
    if (submitting) {
      return
    }
    setMode(nextMode)
    setErrorMessage(null)
    setPassword('')
    setConfirmPassword('')
    setShowPassword(false)
    setShowConfirmPassword(false)
    clearMessages()
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (submitting) {
      return
    }
    setErrorMessage(null)
    clearMessages()

    const normalizedUsername = username.trim().toLowerCase()
    if (!normalizedUsername || !password) {
      setErrorMessage('Enter both your username and password.')
      return
    }

    if (!USERNAME_PATTERN.test(normalizedUsername)) {
      setErrorMessage(
        "Username must be 3-64 characters using letters, numbers, '.', '_' or '-'.",
      )
      return
    }

    if (mode === 'register') {
      if (password.length < 12) {
        setErrorMessage('Password must be at least 12 characters long.')
        return
      }
      if (password.length > 128) {
        setErrorMessage('Password must be at most 128 characters long.')
        return
      }
      if (password !== confirmPassword) {
        setErrorMessage('Password and confirmation do not match.')
        return
      }
    }

    setSubmitting(true)
    try {
      if (mode === 'login') {
        await login(normalizedUsername, password)
      } else {
        await register(normalizedUsername, password)
      }
      setPassword('')
      setConfirmPassword('')
      navigate(destination, { replace: true })
    } catch (error) {
      if (error instanceof ApiError) {
        setErrorMessage(error.detail)
      } else {
        setErrorMessage('Unable to complete authentication right now.')
      }
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="flex min-h-screen flex-col justify-center bg-slate-50 px-4 py-12 sm:px-6 lg:px-8">
      <div className="mx-auto w-full max-w-md">
        <div className="flex flex-col items-center text-center">
          <span className="flex h-12 w-12 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
            <BookOpen className="h-6 w-6" />
          </span>
          <h1 className="mt-4 text-2xl font-semibold tracking-tight text-slate-900">
            Personal Document Assistant
          </h1>
          <p className="mt-1.5 text-sm text-slate-600">
            {mode === 'login'
              ? 'Sign in to access your private document library.'
              : 'Create an account to store and inspect your private documents.'}
          </p>
        </div>

        <div className="mt-8 rounded-2xl border border-slate-200 bg-white p-6 shadow-sm sm:p-8">
          <div className="grid grid-cols-2 gap-1 rounded-lg bg-slate-100 p-1">
            <button
              type="button"
              disabled={submitting}
              onClick={() => switchMode('login')}
              className={[
                'rounded-md py-2 text-sm font-medium transition disabled:cursor-not-allowed',
                mode === 'login'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900',
              ].join(' ')}
            >
              Log in
            </button>
            <button
              type="button"
              disabled={submitting}
              onClick={() => switchMode('register')}
              className={[
                'rounded-md py-2 text-sm font-medium transition disabled:cursor-not-allowed',
                mode === 'register'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900',
              ].join(' ')}
            >
              Create account
            </button>
          </div>

          {sessionMessage && !errorMessage && (
            <div
              role="status"
              className="mt-5 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-sm text-amber-800"
            >
              {sessionMessage}
            </div>
          )}

          {errorMessage && (
            <div
              role="alert"
              className="mt-5 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-sm text-red-700"
            >
              {errorMessage}
            </div>
          )}

          <form onSubmit={handleSubmit} className="mt-5 space-y-4" noValidate>
            <div>
              <label
                htmlFor="username"
                className="block text-sm font-medium text-slate-700"
              >
                Username
              </label>
              <div className="relative mt-1.5">
                <User className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-slate-400" />
                <input
                  id="username"
                  name="username"
                  type="text"
                  autoComplete="username"
                  required
                  disabled={submitting}
                  value={username}
                  onChange={(event) => setUsername(event.target.value)}
                  placeholder="e.g. jane.doe"
                  className="block w-full rounded-lg border border-slate-300 bg-white py-2.5 pr-3 pl-9 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none disabled:bg-slate-50 disabled:text-slate-500"
                />
              </div>
              {mode === 'register' && (
                <p className="mt-1 text-xs text-slate-500">
                  3–64 characters: letters, numbers, <code>.</code>, <code>_</code>, or <code>-</code>.
                </p>
              )}
            </div>

            <div>
              <label
                htmlFor="password"
                className="block text-sm font-medium text-slate-700"
              >
                Password
              </label>
              <div className="relative mt-1.5">
                <Lock className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-slate-400" />
                <input
                  id="password"
                  name="password"
                  type={showPassword ? 'text' : 'password'}
                  autoComplete={
                    mode === 'login' ? 'current-password' : 'new-password'
                  }
                  required
                  disabled={submitting}
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  placeholder={
                    mode === 'register'
                      ? 'At least 12 characters'
                      : 'Enter your password'
                  }
                  className="block w-full rounded-lg border border-slate-300 bg-white py-2.5 pr-10 pl-9 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none disabled:bg-slate-50 disabled:text-slate-500"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((visible) => !visible)}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                  className="absolute top-1/2 right-2.5 -translate-y-1/2 rounded p-1 text-slate-400 transition hover:text-slate-600"
                >
                  {showPassword ? (
                    <EyeOff className="h-4 w-4" />
                  ) : (
                    <Eye className="h-4 w-4" />
                  )}
                </button>
              </div>
            </div>

            {mode === 'register' && (
              <div>
                <label
                  htmlFor="confirm-password"
                  className="block text-sm font-medium text-slate-700"
                >
                  Confirm Password
                </label>
                <div className="relative mt-1.5">
                  <Lock className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-slate-400" />
                  <input
                    id="confirm-password"
                    name="confirmPassword"
                    type={showConfirmPassword ? 'text' : 'password'}
                    autoComplete="new-password"
                    required
                    disabled={submitting}
                    value={confirmPassword}
                    onChange={(event) => setConfirmPassword(event.target.value)}
                    placeholder="Re-enter your password"
                    className="block w-full rounded-lg border border-slate-300 bg-white py-2.5 pr-10 pl-9 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none disabled:bg-slate-50 disabled:text-slate-500"
                  />
                  <button
                    type="button"
                    onClick={() =>
                      setShowConfirmPassword((visible) => !visible)
                    }
                    aria-label={
                      showConfirmPassword
                        ? 'Hide confirm password'
                        : 'Show confirm password'
                    }
                    className="absolute top-1/2 right-2.5 -translate-y-1/2 rounded p-1 text-slate-400 transition hover:text-slate-600"
                  >
                    {showConfirmPassword ? (
                      <EyeOff className="h-4 w-4" />
                    ) : (
                      <Eye className="h-4 w-4" />
                    )}
                  </button>
                </div>
              </div>
            )}

            <button
              type="submit"
              disabled={submitting}
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
            >
              {submitting && <Loader2 className="h-4 w-4 animate-spin" />}
              <span>
                {submitting
                  ? mode === 'login'
                    ? 'Signing in...'
                    : 'Creating account...'
                  : mode === 'login'
                    ? 'Log in'
                    : 'Create account'}
              </span>
            </button>
          </form>

          <div className="mt-6 border-t border-slate-100 pt-4 text-center text-sm text-slate-600">
            {mode === 'login' ? (
              <>
                Need an account?{' '}
                <button
                  type="button"
                  disabled={submitting}
                  onClick={() => switchMode('register')}
                  className="font-medium text-indigo-600 hover:text-indigo-700 disabled:opacity-60"
                >
                  Create account
                </button>
              </>
            ) : (
              <>
                Already have an account?{' '}
                <button
                  type="button"
                  disabled={submitting}
                  onClick={() => switchMode('login')}
                  className="font-medium text-indigo-600 hover:text-indigo-700 disabled:opacity-60"
                >
                  Log in
                </button>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
