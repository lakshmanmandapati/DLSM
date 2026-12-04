import { ChevronDown, ChevronRight } from 'lucide-react'
import { useState } from 'react'
import type { DocumentDetail } from '../../types/document'
import { formatDateTime, formatFileSize } from '../../utils/documentFormat'
import { DocumentStatusBadge } from './DocumentStatusBadge'
import { DocumentTypeBadge } from './DocumentTypeBadge'

interface DocumentMetadataProps {
  document: DocumentDetail
}

export function DocumentMetadata({ document }: DocumentMetadataProps) {
  const [showTechnicalDetails, setShowTechnicalDetails] = useState(false)
  const sha256Display = document.sha256?.trim() ? document.sha256 : null

  return (
    <section
      aria-label="Document metadata"
      className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs"
    >
      <h2 className="text-base font-semibold text-slate-900">
        Document Metadata
      </h2>

      <dl className="mt-4 divide-y divide-slate-100 text-sm">
        <div className="flex items-center justify-between gap-4 py-2.5">
          <dt className="text-slate-500">Document No.</dt>
          <dd className="font-semibold text-slate-900">
            #{document.owner_document_number}
          </dd>
        </div>

        <div className="flex items-start justify-between gap-4 py-2.5">
          <dt className="shrink-0 text-slate-500">Filename</dt>
          <dd className="min-w-0 break-all text-right font-medium text-slate-900">
            {document.name}
          </dd>
        </div>

        <div className="flex items-center justify-between gap-4 py-2.5">
          <dt className="text-slate-500">File type</dt>
          <dd>
            <DocumentTypeBadge fileType={document.file_type} />
          </dd>
        </div>

        <div className="flex items-center justify-between gap-4 py-2.5">
          <dt className="text-slate-500">Status</dt>
          <dd>
            <DocumentStatusBadge status={document.status} />
          </dd>
        </div>

        <div className="flex items-center justify-between gap-4 py-2.5">
          <dt className="text-slate-500">File size</dt>
          <dd className="font-medium text-slate-800">
            {formatFileSize(document.file_size)}
          </dd>
        </div>

        <div className="flex items-center justify-between gap-4 py-2.5">
          <dt className="text-slate-500">Page count</dt>
          <dd className="text-slate-800">
            {document.page_count !== null ? document.page_count : 'Not available'}
          </dd>
        </div>

        <div className="flex items-center justify-between gap-4 py-2.5">
          <dt className="text-slate-500">Imported</dt>
          <dd className="text-right text-slate-800">
            {formatDateTime(document.imported_at)}
          </dd>
        </div>

        <div className="flex items-start justify-between gap-4 py-2.5">
          <dt className="shrink-0 text-slate-500">Collection</dt>
          <dd className="text-right text-slate-800">
            {document.collection_name ?? 'None'}
          </dd>
        </div>

        <div className="py-2.5">
          <dt className="text-slate-500">Description</dt>
          <dd className="mt-1 text-slate-700">
            {document.description?.trim() ? document.description : 'No description provided.'}
          </dd>
        </div>
      </dl>

      <div className="mt-3 border-t border-slate-100 pt-3">
        <button
          type="button"
          onClick={() => setShowTechnicalDetails((open) => !open)}
          aria-expanded={showTechnicalDetails}
          className="flex w-full items-center justify-between text-xs font-medium text-slate-500 transition hover:text-slate-800"
        >
          <span>Technical identifiers</span>
          {showTechnicalDetails ? (
            <ChevronDown className="h-4 w-4" />
          ) : (
            <ChevronRight className="h-4 w-4" />
          )}
        </button>

        {showTechnicalDetails && (
          <dl className="mt-3 space-y-2.5 rounded-lg bg-slate-50 p-3 text-xs">
            <div className="flex items-center justify-between gap-2">
              <dt className="text-slate-500">Internal ID</dt>
              <dd className="font-mono text-slate-800">{document.id}</dd>
            </div>
            <div>
              <dt className="text-slate-500">SHA-256</dt>
              <dd className="mt-1 break-all font-mono text-[11px] text-slate-700">
                {sha256Display ?? 'Not available'}
              </dd>
            </div>
          </dl>
        )}
      </div>
    </section>
  )
}
