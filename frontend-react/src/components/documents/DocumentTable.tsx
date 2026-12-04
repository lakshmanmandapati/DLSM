import { ArrowRight, FileText } from 'lucide-react'
import { Link } from 'react-router-dom'
import type { DocumentSummary } from '../../types/document'
import { formatDateTime, formatFileSize } from '../../utils/documentFormat'
import { DocumentStatusBadge } from './DocumentStatusBadge'
import { DocumentTypeBadge } from './DocumentTypeBadge'

interface DocumentTableProps {
  documents: DocumentSummary[]
}

export function DocumentTable({ documents }: DocumentTableProps) {
  return (
    <>
      {/* Mobile card list */}
      <ul className="divide-y divide-slate-100 md:hidden">
        {documents.map((doc) => (
          <li key={doc.id} className="space-y-3 p-4">
            <div className="flex items-start justify-between gap-3">
              <div className="min-w-0">
                <p className="text-xs font-semibold text-slate-500">
                  Document #{doc.owner_document_number}
                </p>
                <Link
                  to={`/documents/${doc.id}`}
                  className="mt-0.5 flex items-center gap-1.5 font-medium text-slate-900 hover:text-indigo-600"
                >
                  <FileText className="h-4 w-4 shrink-0 text-slate-400" />
                  <span className="truncate">{doc.name}</span>
                </Link>
              </div>
              <DocumentTypeBadge fileType={doc.file_type} />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
              <div className="flex flex-wrap items-center gap-3">
                <span>{formatFileSize(doc.file_size)}</span>
                <span>{formatDateTime(doc.imported_at)}</span>
                <DocumentStatusBadge status={doc.status} />
              </div>
              <Link
                to={`/documents/${doc.id}`}
                className="inline-flex items-center gap-1 rounded-md px-2 py-1 font-medium text-indigo-600 hover:bg-indigo-50"
              >
                <span>Inspect</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>
          </li>
        ))}
      </ul>

      {/* Desktop table */}
      <div className="hidden overflow-x-auto md:block">
        <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
          <thead className="bg-slate-50/80 text-xs font-semibold uppercase tracking-wider text-slate-500">
            <tr>
              <th scope="col" className="px-4 py-3">
                Document No.
              </th>
              <th scope="col" className="px-4 py-3">
                Filename
              </th>
              <th scope="col" className="px-4 py-3">
                Type
              </th>
              <th scope="col" className="px-4 py-3">
                Size
              </th>
              <th scope="col" className="px-4 py-3">
                Added
              </th>
              <th scope="col" className="px-4 py-3">
                Status
              </th>
              <th scope="col" className="px-4 py-3 text-right">
                Action
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 bg-white">
            {documents.map((doc) => (
              <tr key={doc.id} className="transition hover:bg-slate-50/80">
                <td className="whitespace-nowrap px-4 py-3.5 font-medium text-slate-700">
                  #{doc.owner_document_number}
                </td>
                <td className="max-w-xs px-4 py-3.5">
                  <Link
                    to={`/documents/${doc.id}`}
                    className="flex items-center gap-2 font-medium text-slate-900 hover:text-indigo-600"
                  >
                    <FileText className="h-4 w-4 shrink-0 text-slate-400" />
                    <span className="truncate">{doc.name}</span>
                  </Link>
                </td>
                <td className="whitespace-nowrap px-4 py-3.5">
                  <DocumentTypeBadge fileType={doc.file_type} />
                </td>
                <td className="whitespace-nowrap px-4 py-3.5 text-slate-600">
                  {formatFileSize(doc.file_size)}
                </td>
                <td className="whitespace-nowrap px-4 py-3.5 text-slate-600">
                  {formatDateTime(doc.imported_at)}
                </td>
                <td className="whitespace-nowrap px-4 py-3.5">
                  <DocumentStatusBadge status={doc.status} />
                </td>
                <td className="whitespace-nowrap px-4 py-3.5 text-right">
                  <Link
                    to={`/documents/${doc.id}`}
                    className="inline-flex items-center gap-1 rounded-md px-2.5 py-1.5 text-xs font-medium text-indigo-600 transition hover:bg-indigo-50 hover:text-indigo-700"
                  >
                    <span>Inspect</span>
                    <ArrowRight className="h-3.5 w-3.5" />
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}
