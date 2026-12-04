import {
  AlertCircle,
  CheckCircle2,
  Clock,
  HelpCircle,
  Loader2,
  RefreshCw,
  XCircle,
} from 'lucide-react'
import type {
  ProcessingStatus,
  ProcessingStatusResponse,
} from '../../types/document'
import { formatDateTime } from '../../utils/documentFormat'

interface ProcessingStatusPanelProps {
  processing: ProcessingStatusResponse | null
  isLoading: boolean
  isRefreshing: boolean
  isPolling: boolean
  errorMessage: string | null
  onRefresh: () => void
}

interface StatusPresentation {
  label: string
  description: string
  badgeClassName: string
  bannerClassName: string
}

const STATUS_PRESENTATION: Record<ProcessingStatus, StatusPresentation> = {
  not_queued: {
    label: 'Not Queued',
    description:
      'No background extraction or OCR job has been queued for this document.',
    badgeClassName: 'bg-slate-100 text-slate-700 ring-slate-500/20',
    bannerClassName: 'border-slate-200 bg-slate-50 text-slate-700',
  },
  pending: {
    label: 'Pending',
    description:
      'This document is queued for background text extraction and OCR. Extracted pages are not yet available.',
    badgeClassName: 'bg-amber-50 text-amber-800 ring-amber-600/20',
    bannerClassName: 'border-amber-200 bg-amber-50 text-amber-900',
  },
  running: {
    label: 'Running',
    description:
      'Background text extraction and OCR are currently underway. Extracted pages will appear when processing finishes.',
    badgeClassName: 'bg-indigo-50 text-indigo-700 ring-indigo-600/20',
    bannerClassName: 'border-indigo-200 bg-indigo-50 text-indigo-900',
  },
  completed: {
    label: 'Completed',
    description:
      'Background processing has completed. Extracted page results are available below.',
    badgeClassName: 'bg-emerald-50 text-emerald-700 ring-emerald-600/20',
    bannerClassName: 'border-emerald-200 bg-emerald-50 text-emerald-900',
  },
  failed: {
    label: 'Failed',
    description: 'Background processing failed to complete.',
    badgeClassName: 'bg-red-50 text-red-700 ring-red-600/20',
    bannerClassName: 'border-red-200 bg-red-50 text-red-900',
  },
}

function StatusIcon({ status }: { status: ProcessingStatus }) {
  switch (status) {
    case 'completed':
      return <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
    case 'failed':
      return <XCircle className="h-4 w-4 shrink-0 text-red-600" />
    case 'running':
      return <Loader2 className="h-4 w-4 shrink-0 animate-spin text-indigo-600" />
    case 'pending':
      return <Clock className="h-4 w-4 shrink-0 text-amber-600" />
    case 'not_queued':
      return <HelpCircle className="h-4 w-4 shrink-0 text-slate-500" />
  }
}

export function ProcessingStatusPanel({
  processing,
  isLoading,
  isRefreshing,
  isPolling,
  errorMessage,
  onRefresh,
}: ProcessingStatusPanelProps) {
  const presentation = processing
    ? STATUS_PRESENTATION[processing.status]
    : null

  return (
    <section
      aria-label="Background processing status"
      className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
        <div>
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-base font-semibold text-slate-900">
              Background Processing
            </h2>
            {presentation && (
              <span
                className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ring-inset ${presentation.badgeClassName}`}
              >
                {presentation.label}
              </span>
            )}
          </div>
          <p className="mt-0.5 text-xs text-slate-500">
            {isPolling
              ? 'Checking status automatically every 3 seconds while processing is active.'
              : 'Page extraction and Tesseract OCR job status.'}
          </p>
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={isLoading || isRefreshing}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-xs transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${isLoading || isRefreshing ? 'animate-spin' : ''}`}
          />
          <span>{isRefreshing ? 'Refreshing...' : 'Refresh Status'}</span>
        </button>
      </div>

      <div className="mt-4 space-y-4">
        {errorMessage && (
          <div
            role="alert"
            className="flex flex-col gap-3 rounded-lg border border-red-200 bg-red-50 px-3.5 py-3 text-sm text-red-800 sm:flex-row sm:items-center sm:justify-between"
          >
            <div className="flex items-start gap-2">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
              <span>{errorMessage}</span>
            </div>
            <button
              type="button"
              onClick={onRefresh}
              disabled={isLoading || isRefreshing}
              className="inline-flex shrink-0 items-center justify-center rounded-md border border-red-300 bg-white px-2.5 py-1 text-xs font-semibold text-red-700 hover:bg-red-100 disabled:opacity-60"
            >
              Retry
            </button>
          </div>
        )}

        {isLoading && processing === null ? (
          <div className="space-y-2.5" aria-label="Loading processing status">
            <div className="h-12 w-full animate-pulse rounded-lg bg-slate-100" />
            <div className="h-6 w-2/3 animate-pulse rounded bg-slate-100" />
          </div>
        ) : processing && presentation ? (
          <>
            <div
              className={`flex items-start gap-2.5 rounded-lg border px-3.5 py-3 text-sm ${presentation.bannerClassName}`}
            >
              <div className="mt-0.5">
                <StatusIcon status={processing.status} />
              </div>
              <div className="min-w-0 flex-1">
                <p className="font-medium">{presentation.description}</p>
                {processing.status === 'failed' && processing.error_summary && (
                  <p className="mt-1 text-xs opacity-90">
                    {processing.error_summary}
                  </p>
                )}
              </div>
            </div>

            <dl className="grid gap-3 rounded-lg bg-slate-50 p-3.5 text-xs sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <dt className="text-slate-500">Attempts</dt>
                <dd className="mt-0.5 font-medium text-slate-900">
                  {processing.attempt_count}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500">Queued</dt>
                <dd className="mt-0.5 font-medium text-slate-900">
                  {processing.created_at
                    ? formatDateTime(processing.created_at)
                    : 'Not available'}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500">Started</dt>
                <dd className="mt-0.5 font-medium text-slate-900">
                  {processing.started_at
                    ? formatDateTime(processing.started_at)
                    : 'Not started'}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500">Completed</dt>
                <dd className="mt-0.5 font-medium text-slate-900">
                  {processing.completed_at
                    ? formatDateTime(processing.completed_at)
                    : 'Not completed'}
                </dd>
              </div>
            </dl>
          </>
        ) : !errorMessage ? (
          <p className="text-sm text-slate-500">
            Processing status is currently unavailable.
          </p>
        ) : null}
      </div>
    </section>
  )
}
