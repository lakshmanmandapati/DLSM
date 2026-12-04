import { AlertCircle, ArrowLeft, FileWarning, RefreshCw } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { ApiError } from '../api/client'
import {
  getExtractedPages,
  getProcessingStatus,
  inspectDocument,
} from '../api/documents'
import { DocumentMetadata } from '../components/documents/DocumentMetadata'
import { DocumentPreview } from '../components/documents/DocumentPreview'
import { DocumentStatusBadge } from '../components/documents/DocumentStatusBadge'
import { DocumentTypeBadge } from '../components/documents/DocumentTypeBadge'
import { ExtractedPages } from '../components/documents/ExtractedPages'
import { ProcessingStatusPanel } from '../components/documents/ProcessingStatusPanel'
import { useAuth } from '../context/useAuth'
import type {
  DocumentDetail,
  ExtractedPagesResponse,
  ProcessingStatusResponse,
} from '../types/document'
import { formatDateTime, formatFileSize } from '../utils/documentFormat'

const PAGE_LIMIT = 50
const POLL_INTERVAL_MS = 3000

function parseDocumentId(rawId: string | undefined): number | null {
  if (!rawId || !/^[1-9]\d*$/.test(rawId)) {
    return null
  }
  const parsed = Number(rawId)
  return Number.isSafeInteger(parsed) && parsed > 0 ? parsed : null
}

interface LoadedDocumentState {
  forId: number
  document: DocumentDetail
}

interface DocumentErrorState {
  forId: number
  status: number
  message: string
}

interface LoadedProcessingState {
  forId: number
  data: ProcessingStatusResponse
}

interface ProcessingErrorState {
  forId: number
  status: number
  message: string
}

interface LoadedPagesState {
  forId: number
  offset: number
  data: ExtractedPagesResponse
}

interface PagesErrorState {
  forId: number
  message: string
}

export function DocumentDetailPage() {
  const { id } = useParams<{ id: string }>()
  const { accessToken } = useAuth()
  const parsedId = parseDocumentId(id)

  const [loadedDoc, setLoadedDoc] = useState<LoadedDocumentState | null>(null)
  const [docError, setDocError] = useState<DocumentErrorState | null>(null)
  const [isDocRefreshing, setIsDocRefreshing] = useState(false)

  const [loadedStatus, setLoadedStatus] =
    useState<LoadedProcessingState | null>(null)
  const [statusError, setStatusError] = useState<ProcessingErrorState | null>(
    null,
  )
  const [isStatusRefreshing, setIsStatusRefreshing] = useState(false)

  const [pageOffsetState, setPageOffsetState] = useState<{
    forId: number
    offset: number
  } | null>(null)
  const [loadedPages, setLoadedPages] = useState<LoadedPagesState | null>(null)
  const [pagesError, setPagesError] = useState<PagesErrorState | null>(null)
  const [isPagesLoading, setIsPagesLoading] = useState(false)

  const docRequestIdRef = useRef(0)
  const docAbortRef = useRef<AbortController | null>(null)

  const statusRequestIdRef = useRef(0)
  const statusAbortRef = useRef<AbortController | null>(null)

  const pagesRequestIdRef = useRef(0)
  const pagesAbortRef = useRef<AbortController | null>(null)

  const currentPageOffset =
    parsedId !== null && pageOffsetState?.forId === parsedId
      ? pageOffsetState.offset
      : 0

  const fetchDocumentDetail = useCallback(
    (token: string, documentId: number): (() => void) => {
      docAbortRef.current?.abort()
      const controller = new AbortController()
      docAbortRef.current = controller
      const requestId = docRequestIdRef.current + 1
      docRequestIdRef.current = requestId

      inspectDocument(token, documentId, controller.signal)
        .then((result) => {
          if (docRequestIdRef.current !== requestId) {
            return
          }
          setLoadedDoc({ forId: documentId, document: result })
          setDocError(null)
        })
        .catch((error: unknown) => {
          if (controller.signal.aborted || docRequestIdRef.current !== requestId) {
            return
          }
          if (error instanceof ApiError) {
            setDocError({
              forId: documentId,
              status: error.status,
              message: error.detail,
            })
          } else {
            setDocError({
              forId: documentId,
              status: 0,
              message: 'Could not load document details right now.',
            })
          }
        })
        .finally(() => {
          if (docRequestIdRef.current === requestId) {
            setIsDocRefreshing(false)
          }
        })

      return () => {
        controller.abort()
      }
    },
    [],
  )

  const fetchStatus = useCallback(
    (token: string, documentId: number): (() => void) => {
      statusAbortRef.current?.abort()
      const controller = new AbortController()
      statusAbortRef.current = controller
      const requestId = statusRequestIdRef.current + 1
      statusRequestIdRef.current = requestId

      getProcessingStatus(token, documentId, controller.signal)
        .then((result) => {
          if (statusRequestIdRef.current !== requestId) {
            return
          }
          setLoadedStatus({ forId: documentId, data: result })
          setStatusError(null)
        })
        .catch((error: unknown) => {
          if (
            controller.signal.aborted ||
            statusRequestIdRef.current !== requestId
          ) {
            return
          }
          if (error instanceof ApiError) {
            setStatusError({
              forId: documentId,
              status: error.status,
              message: error.detail,
            })
          } else {
            setStatusError({
              forId: documentId,
              status: 0,
              message: 'Could not retrieve background processing status.',
            })
          }
        })
        .finally(() => {
          if (statusRequestIdRef.current === requestId) {
            setIsStatusRefreshing(false)
          }
        })

      return () => {
        controller.abort()
      }
    },
    [],
  )

  const fetchPages = useCallback(
    (token: string, documentId: number, offset: number): (() => void) => {
      pagesAbortRef.current?.abort()
      const controller = new AbortController()
      pagesAbortRef.current = controller
      const requestId = pagesRequestIdRef.current + 1
      pagesRequestIdRef.current = requestId

      getExtractedPages(token, documentId, {
        limit: PAGE_LIMIT,
        offset,
        signal: controller.signal,
      })
        .then((result) => {
          if (pagesRequestIdRef.current !== requestId) {
            return
          }
          setLoadedPages({ forId: documentId, offset, data: result })
          setPagesError(null)
        })
        .catch((error: unknown) => {
          if (
            controller.signal.aborted ||
            pagesRequestIdRef.current !== requestId
          ) {
            return
          }
          setPagesError({
            forId: documentId,
            message:
              error instanceof ApiError
                ? error.detail
                : 'Could not retrieve extracted pages right now.',
          })
        })
        .finally(() => {
          if (pagesRequestIdRef.current === requestId) {
            setIsPagesLoading(false)
          }
        })

      return () => {
        controller.abort()
      }
    },
    [],
  )

  // Fetch document metadata & initial processing status on document ID change
  useEffect(() => {
    if (!accessToken || parsedId === null) {
      return
    }
    const cancelDoc = fetchDocumentDetail(accessToken, parsedId)
    const cancelStatus = fetchStatus(accessToken, parsedId)
    return () => {
      cancelDoc()
      cancelStatus()
    }
  }, [accessToken, parsedId, fetchDocumentDetail, fetchStatus])

  const activeDocument =
    parsedId !== null && loadedDoc?.forId === parsedId
      ? loadedDoc.document
      : null
  const activeDocError =
    parsedId !== null && docError?.forId === parsedId ? docError : null
  const isInitialDocLoading =
    parsedId !== null && activeDocument === null && activeDocError === null

  const activeStatus =
    parsedId !== null && loadedStatus?.forId === parsedId
      ? loadedStatus.data
      : null
  const activeStatusError =
    parsedId !== null && statusError?.forId === parsedId ? statusError : null
  const isInitialStatusLoading =
    parsedId !== null && activeStatus === null && activeStatusError === null

  const activePages =
    parsedId !== null && loadedPages?.forId === parsedId
      ? loadedPages.data
      : null
  const activePagesError =
    parsedId !== null && pagesError?.forId === parsedId
      ? pagesError.message
      : null

  const isStatusActive =
    activeStatus?.status === 'pending' || activeStatus?.status === 'running'
  const shouldPoll =
    Boolean(accessToken) &&
    parsedId !== null &&
    isStatusActive &&
    activeStatusError === null &&
    activeDocError?.status !== 404

  // Controlled polling while job is pending or running (stops on terminal state, error, or unmount)
  useEffect(() => {
    if (!shouldPoll || !accessToken || parsedId === null) {
      return
    }
    let cancelPendingFetch: (() => void) | undefined
    const timerId = window.setTimeout(() => {
      cancelPendingFetch = fetchStatus(accessToken, parsedId)
    }, POLL_INTERVAL_MS)

    return () => {
      window.clearTimeout(timerId)
      cancelPendingFetch?.()
    }
  }, [shouldPoll, accessToken, parsedId, activeStatus, fetchStatus])

  // Fetch extracted pages once job is in a non-active state (or if status check failed while doc exists)
  const canLoadPages =
    Boolean(accessToken) &&
    parsedId !== null &&
    activeDocError?.status !== 404 &&
    !isStatusActive &&
    (activeStatus !== null || activeStatusError !== null)

  useEffect(() => {
    if (!canLoadPages || !accessToken || parsedId === null) {
      return
    }
    return fetchPages(accessToken, parsedId, currentPageOffset)
  }, [canLoadPages, accessToken, parsedId, currentPageOffset, fetchPages])

  function handleRefreshDocument() {
    if (!accessToken || parsedId === null || isInitialDocLoading || isDocRefreshing) {
      return
    }
    setDocError(null)
    setIsDocRefreshing(true)
    fetchDocumentDetail(accessToken, parsedId)
  }

  function handleRefreshStatus() {
    if (!accessToken || parsedId === null || isStatusRefreshing) {
      return
    }
    setStatusError(null)
    setIsStatusRefreshing(true)
    fetchStatus(accessToken, parsedId)
    if (!isStatusActive) {
      setPagesError(null)
      setIsPagesLoading(true)
      fetchPages(accessToken, parsedId, currentPageOffset)
    }
  }

  function handleRetryPages() {
    if (!accessToken || parsedId === null || isStatusActive) {
      return
    }
    setPagesError(null)
    setIsPagesLoading(true)
    fetchPages(accessToken, parsedId, currentPageOffset)
  }

  function handlePageChange(nextOffset: number) {
    if (parsedId === null) {
      return
    }
    setPagesError(null)
    setIsPagesLoading(true)
    setPageOffsetState({ forId: parsedId, offset: nextOffset })
  }

  if (parsedId === null) {
    return (
      <div className="space-y-6">
        <Link
          to="/library"
          className="inline-flex items-center gap-2 text-sm font-medium text-slate-600 transition hover:text-indigo-600"
        >
          <ArrowLeft className="h-4 w-4" />
          <span>Back to Library</span>
        </Link>

        <div
          role="alert"
          className="rounded-xl border border-red-200 bg-white p-8 text-center shadow-xs"
        >
          <FileWarning className="mx-auto h-9 w-9 text-red-500" />
          <h1 className="mt-3 text-lg font-semibold text-slate-900">
            Invalid Document ID
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            The requested document identifier is not a valid positive numeric ID.
          </p>
          <div className="mt-5">
            <Link
              to="/library"
              className="inline-flex items-center rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow-xs transition hover:bg-indigo-700"
            >
              Return to Document Library
            </Link>
          </div>
        </div>
      </div>
    )
  }

  if (isInitialDocLoading) {
    return (
      <div className="space-y-6" aria-label="Loading document details">
        <div className="h-5 w-32 animate-pulse rounded bg-slate-200" />
        <div className="h-24 animate-pulse rounded-xl border border-slate-200 bg-white p-6" />
        <div className="grid gap-6 lg:grid-cols-3">
          <div className="h-72 animate-pulse rounded-xl border border-slate-200 bg-white lg:col-span-2" />
          <div className="h-72 animate-pulse rounded-xl border border-slate-200 bg-white" />
        </div>
      </div>
    )
  }

  if (activeDocError && !activeDocument) {
    const isNotFound = activeDocError.status === 404
    return (
      <div className="space-y-6">
        <Link
          to="/library"
          className="inline-flex items-center gap-2 text-sm font-medium text-slate-600 transition hover:text-indigo-600"
        >
          <ArrowLeft className="h-4 w-4" />
          <span>Back to Library</span>
        </Link>

        <div
          role="alert"
          className="rounded-xl border border-slate-200 bg-white p-8 text-center shadow-xs"
        >
          <AlertCircle
            className={`mx-auto h-9 w-9 ${isNotFound ? 'text-amber-500' : 'text-red-500'}`}
          />
          <h1 className="mt-3 text-lg font-semibold text-slate-900">
            {isNotFound ? 'Document not found' : 'Unable to load document'}
          </h1>
          <p className="mt-1 text-sm text-slate-600">
            {activeDocError.message}
          </p>
          <div className="mt-6 flex flex-wrap justify-center gap-3">
            <Link
              to="/library"
              className="inline-flex items-center rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 shadow-xs transition hover:bg-slate-50"
            >
              Back to Library
            </Link>
            {!isNotFound && (
              <button
                type="button"
                onClick={handleRefreshDocument}
                className="inline-flex items-center rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white shadow-xs transition hover:bg-indigo-700"
              >
                Retry
              </button>
            )}
          </div>
        </div>
      </div>
    )
  }

  if (!activeDocument) {
    return null
  }

  const waitingForInitialPages =
    canLoadPages && activePages === null && activePagesError === null

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Link
          to="/library"
          className="inline-flex items-center gap-2 text-sm font-medium text-slate-600 transition hover:text-indigo-600"
        >
          <ArrowLeft className="h-4 w-4" />
          <span>Back to Library</span>
        </Link>

        <button
          type="button"
          onClick={handleRefreshDocument}
          disabled={isDocRefreshing}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 shadow-xs transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
        >
          <RefreshCw
            className={`h-4 w-4 ${isDocRefreshing ? 'animate-spin' : ''}`}
          />
          <span>{isDocRefreshing ? 'Refreshing...' : 'Refresh'}</span>
        </button>
      </div>

      {activeDocError && (
        <div
          role="alert"
          className="flex flex-col gap-3 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 sm:flex-row sm:items-center sm:justify-between"
        >
          <div className="flex items-start gap-2">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
            <span>{activeDocError.message}</span>
          </div>
          <button
            type="button"
            onClick={handleRefreshDocument}
            disabled={isDocRefreshing}
            className="inline-flex shrink-0 items-center rounded-lg border border-red-300 bg-white px-3 py-1.5 text-xs font-semibold text-red-700 hover:bg-red-100"
          >
            Retry
          </button>
        </div>
      )}

      <header className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded-md bg-slate-100 px-2 py-0.5 text-xs font-semibold text-slate-700">
                Document No. #{activeDocument.owner_document_number}
              </span>
              <DocumentTypeBadge fileType={activeDocument.file_type} />
              <DocumentStatusBadge status={activeDocument.status} />
            </div>

            <h1 className="mt-2.5 break-words text-2xl font-semibold tracking-tight text-slate-900">
              {activeDocument.name}
            </h1>

            <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-500">
              <span>{formatFileSize(activeDocument.file_size)}</span>
              <span>Imported {formatDateTime(activeDocument.imported_at)}</span>
              {activeDocument.page_count !== null && (
                <span>
                  {activeDocument.page_count}{' '}
                  {activeDocument.page_count === 1 ? 'page' : 'pages'}
                </span>
              )}
              {activeDocument.collection_name && (
                <span>Collection: {activeDocument.collection_name}</span>
              )}
            </div>
          </div>
        </div>
      </header>

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="space-y-6 lg:col-span-2">
          <DocumentPreview document={activeDocument} />

          <ProcessingStatusPanel
            processing={activeStatus}
            isLoading={isInitialStatusLoading}
            isRefreshing={isStatusRefreshing}
            isPolling={shouldPoll}
            errorMessage={activeStatusError?.message ?? null}
            onRefresh={handleRefreshStatus}
          />

          <ExtractedPages
            pagesData={activePages}
            processingStatus={activeStatus?.status ?? null}
            isLoading={isPagesLoading || waitingForInitialPages}
            errorMessage={activePagesError}
            limit={PAGE_LIMIT}
            offset={currentPageOffset}
            onPageChange={handlePageChange}
            onRetry={handleRetryPages}
          />
        </div>

        <div>
          <DocumentMetadata document={activeDocument} />
        </div>
      </div>
    </div>
  )
}
