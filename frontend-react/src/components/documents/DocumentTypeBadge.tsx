import type { DocumentFileType } from '../../types/document'

const FILE_TYPE_STYLES: Record<DocumentFileType, string> = {
  PDF: 'bg-rose-50 text-rose-700 ring-rose-600/20',
  TXT: 'bg-sky-50 text-sky-700 ring-sky-600/20',
  CSV: 'bg-emerald-50 text-emerald-700 ring-emerald-600/20',
  MD: 'bg-violet-50 text-violet-700 ring-violet-600/20',
}

export function DocumentTypeBadge({
  fileType,
}: {
  fileType: DocumentFileType
}) {
  return (
    <span
      className={`inline-flex items-center rounded-md px-2 py-0.5 text-xs font-medium ring-1 ring-inset ${FILE_TYPE_STYLES[fileType]}`}
    >
      {fileType}
    </span>
  )
}
