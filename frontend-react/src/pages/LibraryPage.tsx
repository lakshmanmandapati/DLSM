import {
  AlertCircle,
  Files,
  FolderOpen,
  RefreshCw,
  SearchX,
  Upload,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { ApiError } from '../api/client'
import { listDocuments } from '../api/documents'
import { DocumentTable } from '../components/documents/DocumentTable'
import {
  LibraryFilters,
  type SortOption,
  type StatusFilterValue,
  type TypeFilterValue,
} from '../components/documents/LibraryFilters'
import { useAuth } from '../context/useAuth'
import type { DocumentSummary } from '../types/document'
import {
  compareDocumentsByDate,
  compareDocumentsByName,
} from '../utils/documentFormat'

function toLibraryErrorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    return error.detail
  }
  return 'Could not load your document library right now.'
}

export function LibraryPage() {
  const { accessToken } = useAuth()
  const [documents, setDocuments] = useState<DocumentSummary[] | null>(null)
  const [isLoading, setIsLoading] = useState(true)
  const [isRefreshing, setIsRefreshing] = useState(false)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  const [searchQuery, setSearchQuery] = useState('')
  const [fileTypeFilter, setFileTypeFilter] = useState<TypeFilterValue>('ALL')
  const [statusFilter, setStatusFilter] = useState<StatusFilterValue>('ALL')
  const [sortBy, setSortBy] = useState<SortOption>('newest')

  const requestIdRef = useRef(0)
  const abortControllerRef = useRef<AbortController | null>(null)

  const startFetch = useCallback((token: string): (() => void) => {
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
        setErrorMessage(toLibraryErrorMessage(error))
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
  }, [])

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

  function handleClearFilters() {
    setSearchQuery('')
    setFileTypeFilter('ALL')
    setStatusFilter('ALL')
  }

  const normalizedSearch = searchQuery.trim().toLowerCase()
  const hasActiveFilters =
    normalizedSearch.length > 0 ||
    fileTypeFilter !== 'ALL' ||
    statusFilter !== 'ALL'

  const filteredDocuments = useMemo(() => {
    if (!documents) {
      return []
    }

    const filtered = documents.filter((doc) => {
      if (
        normalizedSearch &&
        !doc.name.toLowerCase().includes(normalizedSearch)
      ) {
        return false
      }
      if (fileTypeFilter !== 'ALL' && doc.file_type !== fileTypeFilter) {
        return false
      }
      if (statusFilter !== 'ALL' && doc.status !== statusFilter) {
        return false
      }
      return true
    })

    return [...filtered].sort((a, b) => {
      switch (sortBy) {
        case 'newest':
          return compareDocumentsByDate(a, b, 'desc')
        case 'oldest':
          return compareDocumentsByDate(a, b, 'asc')
        case 'name_asc':
          return compareDocumentsByName(a, b, 'asc')
        case 'name_desc':
          return compareDocumentsByName(a, b, 'desc')
      }
    })
  }, [documents, normalizedSearch, fileTypeFilter, statusFilter, sortBy])

  const showInitialSkeleton = isLoading && documents === null

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
              Document Library
            </h1>
            {documents !== null && (
              <span className="inline-flex items-center rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-semibold text-slate-700">
                {documents.length}{' '}
                {documents.length === 1 ? 'document' : 'documents'}
              </span>
            )}
          </div>
          <p className="mt-1 text-sm text-slate-600">
            Browse, search, filter, and open your personal documents.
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
            to="/upload"
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow-xs transition hover:bg-indigo-700"
          >
            <Upload className="h-4 w-4" />
            <span>Add Document</span>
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
              <p className="font-medium">Unable to load document library</p>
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

      {documents !== null && documents.length > 0 && (
        <LibraryFilters
          searchQuery={searchQuery}
          onSearchChange={setSearchQuery}
          fileTypeFilter={fileTypeFilter}
          onFileTypeChange={setFileTypeFilter}
          statusFilter={statusFilter}
          onStatusChange={setStatusFilter}
          sortBy={sortBy}
          onSortChange={setSortBy}
          totalCount={documents.length}
          matchingCount={filteredDocuments.length}
          hasActiveFilters={hasActiveFilters}
          onClearFilters={handleClearFilters}
        />
      )}

      <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
        {showInitialSkeleton ? (
          <div
            className="space-y-3 p-6"
            aria-label="Loading document library"
          >
            {[0, 1, 2, 3].map((row) => (
              <div
                key={row}
                className="h-11 w-full animate-pulse rounded-lg bg-slate-100"
              />
            ))}
          </div>
        ) : documents === null ? (
          <div className="px-6 py-12 text-center text-sm text-slate-500">
            <FolderOpen className="mx-auto h-8 w-8 text-slate-400" />
            <p className="mt-3">
              Documents could not be displayed while the catalogue request failed.
            </p>
          </div>
        ) : documents.length === 0 ? (
          <div className="px-6 py-14 text-center">
            <Files className="mx-auto h-9 w-9 text-slate-400" />
            <h2 className="mt-3 text-sm font-semibold text-slate-900">
              No documents yet
            </h2>
            <p className="mt-1 text-sm text-slate-500">
              Supported formats include PDF, TXT, CSV, and Markdown (MD).
            </p>
            <div className="mt-5">
              <Link
                to="/upload"
                className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow-xs transition hover:bg-indigo-700"
              >
                <Upload className="h-4 w-4" />
                <span>Add Document</span>
              </Link>
            </div>
          </div>
        ) : filteredDocuments.length === 0 ? (
          <div className="px-6 py-14 text-center">
            <SearchX className="mx-auto h-9 w-9 text-slate-400" />
            <h2 className="mt-3 text-sm font-semibold text-slate-900">
              No matching documents found
            </h2>
            <p className="mt-1 text-sm text-slate-500">
              Try adjusting your filename search or filter selections.
            </p>
            <div className="mt-5">
              <button
                type="button"
                onClick={handleClearFilters}
                className="inline-flex items-center rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 shadow-xs transition hover:bg-slate-50"
              >
                Clear search and filters
              </button>
            </div>
          </div>
        ) : (
          <DocumentTable documents={filteredDocuments} />
        )}
      </section>
    </div>
  )
}
