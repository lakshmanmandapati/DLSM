import type { DocumentStatus } from '../../types/document'

const STATUS_STYLES: Record<DocumentStatus, { label: string; className: string }> = {
  available: {
    label: 'Available',
    className: 'bg-emerald-50 text-emerald-700 ring-emerald-600/20',
  },
  archived: {
    label: 'Archived',
    className: 'bg-slate-100 text-slate-700 ring-slate-500/20',
  },
  processing: {
    label: 'Processing',
    className: 'bg-amber-50 text-amber-700 ring-amber-600/20',
  },
}

export function DocumentStatusBadge({ status }: { status: DocumentStatus }) {
  const config = STATUS_STYLES[status] ?? {
    label: status,
    className: 'bg-slate-100 text-slate-700 ring-slate-500/20',
  }
  return (
    <span
      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ring-inset ${config.className}`}
    >
      {config.label}
    </span>
  )
}
