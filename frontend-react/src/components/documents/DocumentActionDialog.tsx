import { useId, useLayoutEffect, useRef } from 'react'
import type { Authorization } from '../../api/client'
import { deleteDocument, reindexDocument, renameDocument } from '../../api/documents'
import { useAction } from '../../hooks/useAction'
import type { DocumentRecord } from '../../types/document'
import { canReindexDocument, readChunkSettings } from '../../utils/documentOptions'
import { Problem } from '../workspace/Workspace'
import { ChunkSettings } from './ChunkSettings'

const labels = {
  rename: 'Rename document',
  reindex: 'Reindex document',
  delete: 'Delete document',
} as const

export type DocumentAction = keyof typeof labels

export function DocumentActionDialog({ auth, document, kind, onClose, onChanged }: {
  auth: Authorization; document: DocumentRecord; kind: DocumentAction; onClose: () => void; onChanged: () => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const heading = useId()
  const filenameId = useId()
  const action = useAction()
  const canReindex = canReindexDocument(document)

  useLayoutEffect(() => {
    const popup = dialog.current
    if (popup && !popup.open) popup.showModal()
  }, [])

  function close() {
    dialog.current?.close()
    onClose()
  }

  function submit(form: HTMLFormElement) {
    const filename = String(new FormData(form).get('filename') ?? '').trim()
    if (kind === 'rename' && !filename) return
    if (kind === 'reindex' && !canReindex) return
    const options = readChunkSettings(form)

    void action.run(async () => {
      if (kind === 'rename') await renameDocument(auth, document.id, filename)
      if (kind === 'reindex') await reindexDocument(auth, document.id, options)
      if (kind === 'delete') await deleteDocument(auth, document.id)
      close()
      onChanged()
    })
  }

  return <dialog ref={dialog} className="workspace-panel workspace-dialog" aria-labelledby={heading} aria-describedby={filenameId}
    onCancel={(event) => {
      event.preventDefault()
      if (!action.busy) close()
    }}>
    <form className="workspace-stack" onSubmit={(event) => {
      event.preventDefault()
      submit(event.currentTarget)
    }}>
      <div>
        <h2 id={heading}>{labels[kind]}</h2>
        <p id={filenameId} className="workspace-muted text-sm [overflow-wrap:anywhere]">{document.filename}</p>
      </div>
      {kind === 'rename' && <label className="ws-field">Filename
        <input name="filename" defaultValue={document.filename} required maxLength={255} disabled={action.busy} />
      </label>}
      {kind === 'reindex' && <fieldset disabled={action.busy || !canReindex}>
        <ChunkSettings defaults={document.meta_data} />
        {!canReindex && <p className="workspace-muted mt-2 text-sm">This document cannot be reindexed right now.</p>}
      </fieldset>}
      {kind === 'delete' && <p className="text-sm">This permanently deletes the document and its extracted passages.</p>}
      <Problem>{action.error}</Problem>
      <div className="workspace-actions justify-end">
        <button type="button" className="ws-button" disabled={action.busy} onClick={close}>Cancel</button>
        <button type="submit" className={`ws-button ${kind === 'delete' ? 'ws-danger repository-delete-confirm' : 'ws-primary'}`}
          disabled={action.busy || (kind === 'reindex' && !canReindex)}>{labels[kind]}</button>
      </div>
    </form>
  </dialog>
}
