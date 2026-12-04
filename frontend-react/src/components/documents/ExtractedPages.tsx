import {
  AlertCircle,
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  FileText,
  ScanText,
} from 'lucide-react'
import type {
  ExtractedPageStatus,
  ExtractedPagesResponse,
  ProcessingStatus,
} from '../../types/document'

interface ExtractedPagesProps {
  pagesData: ExtractedPagesResponse | null
  processingStatus: ProcessingStatus | null
  isLoading: boolean
  errorMessage: string | null
  limit: number
  offset: number
  onPageChange: (nextOffset: number) => void
  onRetry: () => void
}

const PAGE_STATUS_STYLES: Record<
  ExtractedPageStatus,
  { label: string; className: string }
> = {
  extracted: {
    label: 'Extracted',
    className: 'bg-sky-50 text-sky-700 ring-sky-600/20',
  },
  ocr_extracted: {
    label: 'OCR Extracted',
    className: 'bg-indigo-50 text-indigo-700 ring-indigo-600/20',
  },
  unreadable: {
    label: 'Unreadable',
    className: 'bg-amber-50 text-amber-800 ring-amber-600/20',
  },
}

export function ExtractedPages({
  pagesData,
  processingStatus,
  isLoading,
  errorMessage,
  limit,
  offset,
  onPageChange,
  onRetry,
}: ExtractedPagesProps) {
  const isWaitingForActiveJob =
    processingStatus === 'pending' || processingStatus === 'running'

  const startRange = pagesData && pagesData.pages.length > 0 ? offset + 1 : 0
  const endRange =
    pagesData && pagesData.pages.length > 0
      ? offset + pagesData.pages.length
      : 0
  const hasPrevious = offset > 0
  const hasNext =
    pagesData !== null && offset + pagesData.pages.length < pagesData.total

  return (
    <section
      aria-label="Extracted pages and OCR results"
      className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
        <div className="flex items-center gap-2">
          <ScanText className="h-4 w-4 text-indigo-600" />
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Extracted Text &amp; OCR Results
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Page-by-page text extracted by the background worker (not a rendered PDF binary).
            </p>
          </div>
        </div>

        {pagesData && pagesData.total > 0 && (
          <span className="text-xs font-medium text-slate-500">
            Showing {startRange}–{endRange} of {pagesData.total}{' '}
            {pagesData.total === 1 ? 'page' : 'pages'}
          </span>
        )}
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
              onClick={onRetry}
              disabled={isLoading}
              className="inline-flex shrink-0 items-center justify-center rounded-md border border-red-300 bg-white px-2.5 py-1 text-xs font-semibold text-red-700 hover:bg-red-100 disabled:opacity-60"
            >
              Retry
            </button>
          </div>
        )}

        {isWaitingForActiveJob ? (
          <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50/70 px-5 py-8 text-center">
            <FileText className="mx-auto h-7 w-7 text-slate-400" />
            <p className="mt-2.5 text-sm font-medium text-slate-800">
              Waiting for background processing to finish
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Extracted pages and OCR results will load automatically once processing completes.
            </p>
          </div>
        ) : isLoading && pagesData === null ? (
          <div className="space-y-3" aria-label="Loading extracted pages">
            <div className="h-24 w-full animate-pulse rounded-lg bg-slate-100" />
            <div className="h-24 w-full animate-pulse rounded-lg bg-slate-100" />
          </div>
        ) : pagesData === null ? (
          !errorMessage && (
            <p className="text-sm text-slate-500">
              Extracted pages are currently unavailable.
            </p>
          )
        ) : pagesData.total === 0 || pagesData.pages.length === 0 ? (
          <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50/70 px-5 py-8 text-center">
            <FileText className="mx-auto h-7 w-7 text-slate-400" />
            <p className="mt-2.5 text-sm font-medium text-slate-800">
              No extracted pages available
            </p>
            <p className="mt-1 text-xs text-slate-500">
              {processingStatus === 'failed'
                ? 'Background processing failed before any extracted pages were saved.'
                : 'No extracted pages have been recorded for this document yet.'}
            </p>
          </div>
        ) : (
          <div className="space-y-4">
            {pagesData.pages.map((page) => {
              const badge = PAGE_STATUS_STYLES[page.status] ?? {
                label: page.status,
                className: 'bg-slate-100 text-slate-700 ring-slate-500/20',
              }
              return (
                <article
                  key={page.page_number}
                  className="rounded-lg border border-slate-200 bg-white p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Page {page.page_number}
                    </h3>
                    <span
                      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ring-inset ${badge.className}`}
                    >
                      {badge.label}
                    </span>
                  </div>

                  <div className="mt-3">
                    {page.extracted_text !== null ? (
                      page.extracted_text.trim().length > 0 ? (
                        <pre className="max-h-96 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-slate-200 bg-slate-50 p-3.5 font-mono text-xs leading-relaxed text-slate-800 sm:text-sm">
                          {page.extracted_text}
                        </pre>
                      ) : (
                        <p className="text-xs text-slate-500">
                          This page contains no extracted text.
                        </p>
                      )
                    ) : page.status === 'unreadable' ? (
                      <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2.5 text-xs text-amber-900">
                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                        <span>
                          {page.error_summary ??
                            'This page could not be extracted.'}
                        </span>
                      </div>
                    ) : (
                      <p className="text-xs text-slate-500">
                        No extracted text recorded for this page.
                      </p>
                    )}
                  </div>
                </article>
              )
            })}

            {pagesData.total > limit && (
              <div className="flex items-center justify-between border-t border-slate-100 pt-3">
                <button
                  type="button"
                  disabled={!hasPrevious || isLoading}
                  onClick={() => onPageChange(Math.max(0, offset - limit))}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-xs transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                  <span>Previous pages</span>
                </button>

                <span className="text-xs text-slate-500">
                  {startRange}–{endRange} of {pagesData.total}
                </span>

                <button
                  type="button"
                  disabled={!hasNext || isLoading}
                  onClick={() => onPageChange(offset + limit)}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-xs transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <span>Next pages</span>
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  )
}
