import { useState } from 'react'
import type { DocumentRecord } from '../../types/document'

export function DocumentSelection({ documents, selected, setSelected, disabled }: {
  documents: DocumentRecord[]
  selected: string[]
  setSelected: (ids: string[]) => void
  disabled?: boolean
}) {
  const [filter, setFilter] = useState('')
  const visible = documents.filter((document) => document.filename.toLowerCase().includes(filter.trim().toLowerCase()))
  return <details className="ws-details">
    <summary>{selected.length ? `${selected.length} selected documents` : 'Limit to specific documents'}</summary>
    <fieldset disabled={disabled} className="mt-3 space-y-2">
      <legend className="sr-only">Document selection</legend>
      <label className="ws-field">Filter document names
        <input type="search" value={filter} onChange={(event) => setFilter(event.target.value)} />
      </label>
      <div className="max-h-42 space-y-1 overflow-y-auto">
        {visible.map((document) => {
          const checked = selected.includes(document.id)
          return <label key={document.id} className="flex items-start gap-2 py-1 text-sm">
            <input type="checkbox" className="mt-1" checked={checked} disabled={!checked && selected.length >= 50}
              onChange={() => setSelected(checked ? selected.filter((id) => id !== document.id) : [...selected, document.id])} />
            <span className="break-all">{document.filename} <span className="workspace-muted">· v{document.version}</span></span>
          </label>
        })}
        {visible.length === 0 && <p className="workspace-muted text-sm">No matching indexed documents.</p>}
      </div>
      {selected.length > 0 && <button className="ws-button" type="button" onClick={() => setSelected([])}>Clear selection</button>}
    </fieldset>
  </details>
}
