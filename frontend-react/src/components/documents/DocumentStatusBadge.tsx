import type { DocumentRecord } from '../../types/document'

export function DocumentStatusBadge({ document }: { document: DocumentRecord }) {
  const status = document.meta_data.quarantined ? 'Quarantined'
    : document.status === 'completed' ? 'Ready'
      : document.status === 'pending' ? document.meta_data.progress?.stage === 'paused' ? 'Paused' : 'Queued'
        : document.status === 'processing' ? 'Processing'
          : document.status === 'failed' ? 'Failed' : document.status
  return <span className={`ws-status ws-status-${status.toLowerCase()}`}>{status}</span>
}
