import {
  AlertCircle,
  FileCode2,
  FileSpreadsheet,
  FileText,
  Files,
  FolderOpen,
  RefreshCw,
  Upload,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { ApiError } from '../api/client'
import { listDocuments } from '../api/documents'
import { RecentDocumentsTable } from '../components/dashboard/RecentDocumentsTable'
import { StatCard } from '../components/dashboard/StatCard'
import { useAuth } from '../context/useAuth'
import type { DocumentFileType, DocumentSummary } from '../types/document'

const RECENT_LIMIT = 5

interface DocumentStats {
  total: number
  PDF: number
  TXT: number
  CSV: number
  MD: number
}

function computeStats(documents: DocumentSummary[]): DocumentStats {
  const counts: Record<DocumentFileType, number> = {
    PDF: 0,
    TXT: 0,
    CSV: 0,
    MD: 0,
  }
  for (const doc of documents) {
    if (doc.file_type in counts) {
      counts[doc.file_type] += 1
    }
  }
  return {
    total: documents.length,
    ...counts,
  }
}

function parseTimestamp(value: string | null | undefined): number | null {
  if (!value) {
    return null
  }
  const timestamp = Date.parse(value)
  return Number.isNaN(timestamp) ? null : timestamp
}

function selectRecentDocuments(documents: DocumentSummary[]): DocumentSummary[] {
  return [...documents]
    .sort((a, b) => {
      const timeA = parseTimestamp(a.imported_at)
      const timeB = parseTimestamp(b.imported_at)
      if (timeA !== null && timeB !== null && timeA !== timeB) {
        return timeB - timeA
      }
      if (timeA !== null && timeB === null) {
        return -1
      }
      if (timeA === null && timeB !== null) {
        return 1
      }
      return b.id - a.id
    })
    .slice(0, RECENT_LIMIT)
}

function toDashboardErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    return error.detail
  }
  return 'Could not load your document dashboard right now.'
}

export function DashboardPage() {
  const { accessToken, user } = useAuth()
  const [documents, setDocuments] = useState<DocumentSummary[] | null>(null)
  const [isLoading, setIsLoading] = useState(true)
  const [isRefreshing, setIsRefreshing] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  const requestIdRef = useRef(0)
  const abortControllerRef = useRef<AbortController | null>(null)

  const startFetch = useCallback(
    (token: string): (() => void) => {
      abortControllerRef.current?.abort()
      const controller = new AbortController()
      abortControllerRef.current = controller
      const requestId = requestIdRef.current + 1
      requestIdRef.current = requestId

      listDocuments(token, { signal: controller.signal })
        .then((result) => {
          if (requestIdRef.current !== requestId) {
            return
          }
          setDocuments(result)
          setErrorMessage(null)
        })
        .catch((error: unknown) => {
          if (controller.signal.aborted || requestIdRef.current !== requestId) {
            return
          }
          setErrorMessage(toDashboardErrorMessage(error))
        })
        .finally(() => {
          if (requestIdRef.current === requestId) {
            setIsLoading(false)
            setIsRefreshing(false)
          }
        })

      return () => {
        controller.abort()
      }
    },
    [],
  )

  useEffect(() => {
    if (!accessToken) {
      return
    }
    return startFetch(accessToken)
  }, [accessToken, startFetch])

  function handleReload() {
    if (!accessToken || isLoading || isRefreshing) {
      return
    }
    setErrorMessage(null)
    if (documents === null) {
      setIsLoading(true)
    } else {
      setIsRefreshing(true)
    }
    startFetch(accessToken)
  }

  const stats = useMemo(
    () => (documents ? computeStats(documents) : null),
    [documents],
  )

  const recentDocuments = useMemo(
    () => (documents ? selectRecentDocuments(documents) : []),
    [documents],
  )

  const showStatsSkeleton = isLoading && documents === null

  return (
    <div className="space-y-8">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Document Library Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            Welcome back,{' '}
            <span className="font-medium text-slate-900">
              {user?.username ?? 'Account'}
            </span>
            . View a live overview of your personal document catalogue and recent imports.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={handleReload}
            disabled={isLoading || isRefreshing}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 shadow-xs transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
          >
            <RefreshCw
              className={`h-4 w-4 ${isLoading || isRefreshing ? 'animate-spin' : ''}`}
            />
            <span>{isRefreshing ? 'Refreshing...' : 'Refresh'}</span>
          </button>

          <Link
            to="/library"
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 shadow-xs transition hover:bg-slate-50"
          >
            <FolderOpen className="h-4 w-4" />
            <span>Document Library</span>
          </Link>

          <Link
            to="/upload"
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow-xs transition hover:bg-indigo-700"
          >
            <Upload className="h-4 w-4" />
            <span>Upload Document</span>
          </Link>
        </div>
      </div>

      {errorMessage && (
        <div
          role="alert"
          className="flex flex-col gap-3 rounded-xl border border-red-200 bg-red-50 px-4 py-3.5 text-sm text-red-800 sm:flex-row sm:items-center sm:justify-between"
        >
          <div className="flex items-start gap-2.5">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
            <div>
              <p className="font-medium">Unable to load dashboard data</p>
              <p className="mt-0.5 text-red-700">{errorMessage}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={handleReload}
            disabled={isLoading || isRefreshing}
            className="inline-flex shrink-0 items-center justify-center rounded-lg border border-red-300 bg-white px-3 py-1.5 text-xs font-semibold text-red-700 shadow-xs transition hover:bg-red-100 disabled:opacity-60"
          >
            Retry
          </button>
        </div>
      )}

      <section
        aria-label="Document statistics"
        className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5"
      >
        <StatCard
          label="Total Documents"
          value={stats?.total ?? null}
          helper="Across 4 supported formats"
          icon={Files}
          isLoading={showStatsSkeleton}
          accentClassName="bg-indigo-50 text-indigo-600"
        />
        <StatCard
          label="PDF Documents"
          value={stats?.PDF ?? null}
          helper="Selectable & OCR-ready PDFs"
          icon={FileText}
          isLoading={showStatsSkeleton}
          accentClassName="bg-rose-50 text-rose-600"
        />
        <StatCard
          label="TXT Documents"
          value={stats?.TXT ?? null}
          helper="UTF-8 plain text files"
          icon={FileText}
          isLoading={showStatsSkeleton}
          accentClassName="bg-sky-50 text-sky-600"
        />
        <StatCard
          label="CSV Documents"
          value={stats?.CSV ?? null}
          helper="Structured tabular files"
          icon={FileSpreadsheet}
          isLoading={showStatsSkeleton}
          accentClassName="bg-emerald-50 text-emerald-600"
        />
        <StatCard
          label="MD Documents"
          value={stats?.MD ?? null}
          helper="Markdown documents"
          icon={FileCode2}
          isLoading={showStatsSkeleton}
          accentClassName="bg-violet-50 text-violet-600"
        />
      </section>

      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
        <div className="flex flex-col gap-2 border-b border-slate-200 px-6 py-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Recently Added Documents
            </h2>
            <p className="mt-0.5 text-sm text-slate-500">
              Showing up to your 5 most recently imported documents.
            </p>
          </div>
          {documents && documents.length > 0 && (
            <Link
              to="/library"
              className="text-sm font-medium text-indigo-600 hover:text-indigo-700"
            >
              View all ({documents.length})
            </Link>
          )}
        </div>

        {showStatsSkeleton ? (
          <div className="space-y-3 p-6" aria-label="Loading recent documents">
            {[0, 1, 2].map((row) => (
              <div
                key={row}
                className="h-10 w-full animate-pulse rounded-lg bg-slate-100"
              />
            ))}
          </div>
        ) : documents === null ? (
          <div className="px-6 py-10 text-center text-sm text-slate-500">
            Recent documents could not be displayed while the catalogue request failed.
          </div>
        ) : recentDocuments.length === 0 ? (
          <div className="px-6 py-12 text-center">
            <Files className="mx-auto h-9 w-9 text-slate-400" />
            <h3 className="mt-3 text-sm font-semibold text-slate-900">
              No documents yet
            </h3>
            <p className="mt-1 text-sm text-slate-500">
              Documents you upload (PDF, TXT, CSV, or MD) will appear here with their Document No. and import details.
            </p>
            <div className="mt-5">
              <Link
                to="/upload"
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow-xs transition hover:bg-indigo-700"
              >
                <Upload className="h-4 w-4" />
                <span>Upload your first document</span>
              </Link>
            </div>
          </div>
        ) : (
          <RecentDocumentsTable documents={recentDocuments} />
        )}
      </section>
    </div>
  )
}
