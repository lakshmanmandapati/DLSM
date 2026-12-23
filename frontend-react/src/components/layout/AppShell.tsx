import { useEffect, useState } from 'react'
import {
  Activity,
  BookOpen,
  ChevronDown,
  FolderOpen,
  Search,
  Share2,
  LogOut,
  MessageSquareText,
  Moon,
  Sun,
} from 'lucide-react'
import { Link, NavLink, Outlet, useMatch, useNavigate, useSearchParams } from 'react-router-dom'
import { listRepositories } from '../../api/documents'
import { useAuth } from '../../context/useAuth'
import { useResource } from '../../hooks/useResource'
import type { Repository } from '../../types/document'

type Theme = 'light' | 'dark'

export type WorkspaceContext = {
  repositories: ReturnType<typeof useResource<Repository[]>>
  repository: Repository | undefined
}

const NAV_ITEMS = [
  { to: '/', label: 'Library', icon: FolderOpen, end: true },
  { to: '/ask', label: 'Ask', icon: MessageSquareText, end: false },
  { to: '/search', label: 'Search', icon: Search, end: false },
] as const

function readTheme(): Theme {
  try {
    return localStorage.getItem('document-assistant.theme') === 'dark' ? 'dark' : 'light'
  } catch {
    return 'light'
  }
}

export function AppShell() {
  const [theme, setTheme] = useState<Theme>(readTheme)
  const [isLoggingOut, setIsLoggingOut] = useState(false)
  const [lastRepositoryId, setLastRepositoryId] = useState<string>()
  const { authorization, user, logout } = useAuth()
  const navigate = useNavigate()
  const [params] = useSearchParams()
  const isAsk = useMatch('/ask') !== null
  const isLibrary = useMatch('/') !== null
  const isRepositoryPage = isAsk || isLibrary
  const repositories = useResource(authorization && isRepositoryPage ? (isAsk ? 'ask' : 'library') : null,
    (signal) => listRepositories(authorization!, signal))
  const availableRepositories = repositories.data
  const requestedRepositoryId = isRepositoryPage ? params.get('repository') : null
  const repository = availableRepositories?.find((item) => item.id === requestedRepositoryId)
    ?? availableRepositories?.find((item) => item.id === lastRepositoryId)
    ?? availableRepositories?.[0]
  const repositoryId = repository?.id
  if (availableRepositories && repositoryId !== lastRepositoryId) setLastRepositoryId(repositoryId)

  const navigationRepositoryId = availableRepositories ? repositoryId : requestedRepositoryId ?? lastRepositoryId
  const repositorySearch = navigationRepositoryId ? `?${new URLSearchParams({ repository: navigationRepositoryId })}` : ''
  const workspace: WorkspaceContext = { repositories, repository }

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try { localStorage.setItem('document-assistant.theme', theme) } catch { /* Theme still applies for this session. */ }
  }, [theme])

  async function handleLogout() {
    if (isLoggingOut) return
    setIsLoggingOut(true)
    try {
      await logout()
      navigate('/login', { replace: true })
    } finally {
      setIsLoggingOut(false)
    }
  }

  return (
    <div className={`bg-transparent text-slate-900 ${isRepositoryPage ? 'grid h-dvh grid-rows-[auto_minmax(0,1fr)]' : 'min-h-screen'}`}>
      <header className="sticky top-0 z-30 min-w-0 bg-transparent px-3 py-3 sm:px-6">
        <div className="mx-auto flex max-w-7xl justify-center">
          <div className="flex max-w-full items-center gap-1 rounded-full border border-slate-200/70 bg-white/50 p-1.5 shadow-md backdrop-blur-xl backdrop-saturate-150 sm:gap-2 sm:px-2">
            <Link to={`/${repositorySearch}`} aria-label="Home" className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-indigo-700 transition hover:bg-indigo-50">
              <BookOpen size={20} aria-hidden />
            </Link>

            <nav aria-label="Primary" className="flex min-w-0 items-center gap-0.5 overflow-x-auto sm:gap-1">
            {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
              <NavLink key={to} to={to === '/' || to === '/ask' ? to + repositorySearch : to} end={end} aria-label={label} title={label} className={({ isActive }) => [
                'flex shrink-0 items-center gap-2 rounded-full px-2.5 py-2 text-sm font-medium transition sm:px-3.5',
                isActive ? 'bg-white text-indigo-700 shadow-sm ring-1 ring-slate-200' : 'text-slate-600 hover:bg-white/80 hover:text-slate-900',
              ].join(' ')}>
                <Icon size={16} aria-hidden />
                <span className="hidden sm:inline">{label}</span>
              </NavLink>
            ))}
            </nav>

            <button type="button" onClick={() => setTheme((value) => value === 'light' ? 'dark' : 'light')}
              aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} mode`} title={`Switch to ${theme === 'light' ? 'dark' : 'light'} mode`}
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full text-slate-600 transition hover:bg-slate-100 hover:text-slate-900">
              {theme === 'light' ? <Moon size={18} aria-hidden /> : <Sun size={18} aria-hidden />}
            </button>

            <details className="group relative shrink-0">
              <summary className="flex max-w-28 cursor-pointer list-none items-center gap-1 rounded-full px-2.5 py-2 text-sm text-slate-700 transition hover:bg-slate-100 [&::-webkit-details-marker]:hidden sm:max-w-40 sm:gap-2 sm:px-3">
                <span className="max-w-16 truncate sm:max-w-28">{user?.username ?? 'Account'}</span>
                <ChevronDown size={15} className="shrink-0 text-slate-500 transition-transform group-open:rotate-180" aria-hidden />
              </summary>
              <div className="absolute right-0 top-full z-40 pt-2">
                <div className="w-44 rounded-xl border border-slate-200 bg-white p-1.5 shadow-lg">
                  <p className="truncate px-3 py-2 text-xs text-slate-500">Signed in as {user?.username ?? 'Account'}</p>
                  <NavLink to="/status" onClick={(event) => { const menu = event.currentTarget.closest('details'); if (menu) menu.open = false }}
                    className="flex items-center gap-2 rounded-lg px-3 py-2 text-sm text-slate-700 hover:bg-slate-100">
                    <Activity size={16} aria-hidden />System status
                  </NavLink>
                  <NavLink to="/shares" onClick={(event) => { const menu = event.currentTarget.closest('details'); if (menu) menu.open = false }}
                    className="flex items-center gap-2 rounded-lg px-3 py-2 text-sm text-slate-700 hover:bg-slate-100">
                    <Share2 size={16} aria-hidden />Share links
                  </NavLink>
                  <button type="button" onClick={() => void handleLogout()} disabled={isLoggingOut}
                    className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-sm font-medium text-red-600 transition hover:bg-red-50 hover:text-red-700 disabled:opacity-50">
                    <LogOut size={16} aria-hidden />{isLoggingOut ? 'Logging out…' : 'Log out'}
                  </button>
                </div>
              </div>
            </details>
          </div>
        </div>
      </header>
      <main className={isAsk ? 'min-h-0 min-w-0' : `mx-auto min-w-0 max-w-7xl px-4 py-5 sm:px-6 lg:px-8 lg:py-7${isLibrary ? ' library-main w-full min-h-0' : ''}`}>
        <Outlet context={workspace} />
      </main>
    </div>
  )
}
