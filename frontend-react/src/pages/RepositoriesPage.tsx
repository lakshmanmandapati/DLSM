import { canReindexDocument, isProcessing } from '../utils/documentOptions'
import { useEffect, useId, useLayoutEffect, useRef, useState } from 'react'
import { FileText, Folder, Pencil, Plus, RefreshCw, Search, Settings, Share2, Trash2, Upload, X } from 'lucide-react'
import { Link, useOutletContext, useSearchParams } from 'react-router-dom'
import { deleteRepository, getRepository, listDocuments, saveRepository } from '../api/documents'
import type { Authorization } from '../api/client'
import { DocumentStatusBadge } from '../components/documents/DocumentStatusBadge'
import { DocumentActionDialog, type DocumentAction } from '../components/documents/DocumentActionDialog'
import type { WorkspaceContext } from '../components/layout/AppShell'
import { ShareControls } from '../components/workspace/SharePanel'
import { Empty, Loading, PageHeading, Problem } from '../components/workspace/Workspace'
import { useAuth } from '../context/useAuth'
import { useAction } from '../hooks/useAction'
import { useResource } from '../hooks/useResource'
import { formatDateTime, formatFileSize } from '../utils/documentFormat'

export function RepositoriesPage() {
  const { authorization } = useAuth()
  const [, setParams] = useSearchParams()
  const { repositories, repository } = useOutletContext<WorkspaceContext>()
  const create = useAction()
  const [creating, setCreating] = useState(false)

  async function addRepository(name: string) {
    if (!authorization) return
    const added = await saveRepository(authorization, null, name)
    repositories.replace([added, ...(repositories.data ?? [])])
    repositories.reload()
    setParams({ repository: added.id })
    setCreating(false)
  }

  return <div className="workspace library-workspace">
    <PageHeading title="Document library" description="Organize, index, and explore your source documents."
      actions={<>
        <Link className="ws-button" to={repository ? `/search?repository=${repository.id}` : '/search'}><Search size={16} /> Search content</Link>
        <Link className="ws-button ws-primary" to={repository ? `/upload?repository=${repository.id}` : '/upload'}><Upload size={16} /> Upload files</Link>
      </>} />
    <Problem retry={repositories.reload}>{repositories.error}</Problem>
    <div className="workspace-split library-panes">
      <aside className="workspace-panel workspace-stack library-sidebar" aria-label="Repositories">
        <div className="workspace-actions justify-between"><h2>Repositories</h2>
          <button type="button" className="ws-button" aria-label="New repository" aria-expanded={creating}
            onClick={() => setCreating(!creating)}><Plus size={16} /></button>
        </div>
        {creating && <form className="workspace-stack" onSubmit={(event) => {
          event.preventDefault()
          const name = String(new FormData(event.currentTarget).get('name')).trim()
          if (name) void create.run(() => addRepository(name))
        }}>
          <label className="ws-field">Repository name<input name="name" required maxLength={255} /></label>
          <Problem>{create.error}</Problem>
          <button className="ws-button ws-primary" disabled={create.busy}>Create repository</button>
        </form>}
        {repositories.loading && <Loading>Loading repositories…</Loading>}
        {repositories.data?.length === 0 && <p className="workspace-muted text-sm">Create a repository to start adding files.</p>}
        <ul className="grid min-w-0 grid-cols-1 gap-1">
          {repositories.data?.map((item) => <li key={item.id}>
            <Link className={`ws-button w-full justify-start! ${repository?.id === item.id ? 'ws-selected' : ''}`}
              aria-current={repository?.id === item.id ? 'true' : undefined} to={`/?repository=${item.id}`}>
              <Folder size={16} className="shrink-0" /><span className="min-w-0 truncate">{item.name}</span>
            </Link>
          </li>)}
        </ul>
      </aside>
      {authorization && repository ? <RepositoryLibrary key={repository.id} auth={authorization} id={repository.id}
        name={repository.name} refresh={() => repositories.reload()} onDeleted={() => {
          repositories.replace((repositories.data ?? []).filter((item) => item.id !== repository.id))
          repositories.reload()
          setParams({})
        }} /> : repositories.data && <Empty>Your documents will appear here after you create a repository.</Empty>}
    </div>
  </div>
}

function RepositoryLibrary({ auth, id, name, refresh, onDeleted }: {
  auth: Authorization; id: string; name: string; refresh: () => void; onDeleted: () => void
}) {
  const library = useResource(id, async (signal) => {
    const [repository, documents] = await Promise.all([getRepository(auth, id, signal), listDocuments(auth, id, signal)])
    return { repository, documents }
  }, (result) => result.documents.some(isProcessing))
  const action = useAction()
  const [activeDialog, setActiveDialog] = useState<'settings' | 'share' | null>(null)
  const [documentAction, setDocumentAction] = useState<{ id: string; kind: DocumentAction } | null>(null)
  const filenameFilter = useRef<HTMLInputElement>(null)
  const documentList = useRef<HTMLUListElement>(null)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [refreshingDocuments, setRefreshingDocuments] = useState(false)
  const dialog = useRef<HTMLDialogElement>(null)
  const opener = useRef<HTMLButtonElement>(null)
  const refreshTimer = useRef<number | undefined>(undefined)
  const dialogTitle = useId()
  const [filter, setFilter] = useState('')
  const [type, setType] = useState('')
  const [status, setStatus] = useState('')
  const [order, setOrder] = useState('new')
  const documents = library.data?.documents ?? []
  const actionDocument = documents.find((document) => document.id === documentAction?.id)
  const types = [...new Set(documents.map((document) => document.file_type))].sort()
  const displayed = documents.filter((document) =>
    (!type || document.file_type === type) &&
    (!status || (status === 'quarantined' ? document.meta_data.quarantined : document.status === status)) &&
    document.filename.toLowerCase().includes(filter.trim().toLowerCase()))
  if (order === 'old') displayed.reverse()
  if (order === 'filename' || order === 'filename-desc') {
    displayed.sort((a, b) => a.filename.localeCompare(b.filename, undefined, { numeric: true }))
    if (order === 'filename-desc') displayed.reverse()
  }

  useLayoutEffect(() => {
    const popup = dialog.current
    if (activeDialog && popup && !popup.open) popup.showModal()
    if (!activeDialog && popup?.open) {
      popup.close()
      opener.current?.focus()
    }
  }, [activeDialog])

  useLayoutEffect(() => {
    if (documentList.current) documentList.current.scrollTop = 0
  }, [filter, type, status, order])

  useEffect(() => () => window.clearTimeout(refreshTimer.current), [])

  function refreshDocuments() {
    window.clearTimeout(refreshTimer.current)
    setRefreshingDocuments(true)
    library.reload()
    refreshTimer.current = window.setTimeout(() => setRefreshingDocuments(false), 1000)
  }

  function openDialog(kind: 'settings' | 'share', button: HTMLButtonElement) {
    opener.current = button
    setActiveDialog(kind)
  }

  function closeDialog() {
    setActiveDialog(null)
    setConfirmDelete(false)
  }

  return <section className="workspace-panel workspace-stack library-repository" aria-label="Repository documents"
    aria-busy={refreshingDocuments}>
    <div className="workspace-actions justify-between">
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <h2 className="min-w-0 break-all">{name}</h2>
          <div className="inline-flex shrink-0 gap-1">
            <button className="ws-button repository-icon" type="button" aria-label="Repository settings" title="Repository settings"
              aria-haspopup="dialog" onClick={(event) => openDialog('settings', event.currentTarget)}>
              <Settings size={17} aria-hidden />
            </button>
            <button className="ws-button repository-icon" type="button" aria-label="Share repository" title="Share repository"
              aria-haspopup="dialog" onClick={(event) => openDialog('share', event.currentTarget)}>
              <Share2 size={17} aria-hidden />
            </button>
          </div>
        </div>
        {library.data && <p className="workspace-muted text-sm">{library.data.repository.document_count} documents · {library.data.repository.ready_count} ready</p>}
      </div>
      <div className="workspace-actions library-repository-actions">
        <button className="ws-button" type="button" aria-busy={refreshingDocuments}
          onClick={refreshDocuments}>
          <RefreshCw size={15} className={refreshingDocuments ? 'animate-spin' : undefined} aria-hidden /> Refresh documents
        </button>
        <Link className="ws-button" to={`/ask?repository=${id}`}>Ask</Link>
        <Link className="ws-button" to={`/embeddings/${id}`}>Embedding map</Link>
      </div>
    </div>
    <dialog className="workspace-panel workspace-dialog" ref={dialog} aria-labelledby={dialogTitle}
      onCancel={(event) => { event.preventDefault(); if (!action.busy) closeDialog() }}>
      <div className="workspace-stack">
        <header className="workspace-dialog-header">
          <div className="min-w-0">
            <h2 id={dialogTitle}>{activeDialog === 'share' ? 'Share repository' : 'Repository settings'}</h2>
            <p className="workspace-muted break-all text-sm">{name}</p>
          </div>
          <button className="ws-button repository-icon shrink-0" type="button" aria-label="Close dialog" title="Close dialog"
            disabled={action.busy} onClick={closeDialog}><X size={18} aria-hidden /></button>
        </header>
        {activeDialog === 'settings' && <>
          {confirmDelete ? <div className="workspace-stack">
            <h3>Delete this repository?</h3>
            <p className="workspace-muted text-sm">This will permanently delete its documents, conversations, and share links.</p>
            <div className="workspace-actions justify-end">
              <button type="button" className="ws-button" disabled={action.busy} autoFocus
                onClick={() => setConfirmDelete(false)}>Cancel</button>
              <button type="button" className="ws-button ws-danger repository-delete-confirm" disabled={action.busy}
                onClick={() => void action.run(async () => { await deleteRepository(auth, id); onDeleted() })}>Delete permanently</button>
            </div>
          </div> : <>
            <form className="workspace-stack" onSubmit={(event) => {
              event.preventDefault()
              const newName = String(new FormData(event.currentTarget).get('name')).trim()
              if (newName) void action.run(async () => {
                await saveRepository(auth, id, newName)
                refresh()
                library.reload()
                closeDialog()
              })
            }}>
              <label className="ws-field">Repository name<input name="name" key={name} defaultValue={name} required maxLength={255} /></label>
              <button className="ws-button ws-primary justify-self-start" disabled={action.busy}>Rename repository</button>
            </form>
            <div className="repository-dialog-delete">
              <button type="button" className="ws-button ws-danger" disabled={action.busy} onClick={() => setConfirmDelete(true)}>
                <Trash2 size={15} aria-hidden /> Delete repository
              </button>
            </div>
          </>}
          <Problem>{action.error}</Problem>
        </>}
        <ShareControls auth={auth} kind="documents_repository" id={id} active={activeDialog === 'share'} />
      </div>
    </dialog>
    <Problem retry={library.reload}>{library.error}</Problem>
    {library.loading && <Loading>Loading documents…</Loading>}
    {!!documents.length && <div className="workspace-fields library-filters">
      <label className="ws-field">Filename<input ref={filenameFilter} type="search" placeholder="Filter documents" value={filter} onChange={(event) => setFilter(event.target.value)} /></label>
      <label className="ws-field">File type<select value={type} onChange={(event) => setType(event.target.value)}>
        <option value="">All file types</option>{types.map((fileType) => <option key={fileType} value={fileType}>{fileType.toUpperCase()}</option>)}
      </select></label>
      <label className="ws-field">Indexing status<select value={status} onChange={(event) => setStatus(event.target.value)}>
        <option value="">All statuses</option><option value="completed">Ready</option><option value="pending">Queued or paused</option>
        <option value="processing">Processing</option><option value="failed">Failed</option><option value="quarantined">Quarantined</option>
      </select></label>
      <label className="ws-field">Sort by<select value={order} onChange={(event) => setOrder(event.target.value)}>
        <option value="new">Newest first</option><option value="old">Oldest first</option><option value="filename">Filename A–Z</option><option value="filename-desc">Filename Z–A</option>
      </select></label>
    </div>}
    {library.data && !displayed.length && <Empty>{documents.length ? 'No documents match these filters.' : 'This repository has no documents. Upload files to start indexing.'}</Empty>}
    {displayed.length > 0 && <div className="document-list-frame">
      <ul ref={documentList} aria-label="Documents" tabIndex={0}
        className={`document-list grid gap-2 ${refreshingDocuments ? 'is-refreshing' : ''}`}>
      {displayed.map((document) => <li className="workspace-panel flex flex-wrap items-start justify-between gap-3" key={document.id}>
        <div className="flex min-w-0 flex-[1_1_15rem] items-start gap-3">
          <span className="ws-selected grid size-10 shrink-0 place-items-center rounded-lg"><FileText size={19} aria-hidden /></span>
          <div className="min-w-0 [overflow-wrap:anywhere]">
            <Link className="font-semibold" to={`/documents/${document.id}`}>{document.filename}</Link>
            <p className="workspace-muted mt-0.5 text-sm">
              {document.file_type.toUpperCase()} · v{document.version} · {formatFileSize(document.file_size)}
              {typeof document.meta_data.chunk_count === 'number' && ` · ${document.meta_data.chunk_count} ${document.meta_data.chunk_count === 1 ? 'chunk' : 'chunks'}`}
              {typeof document.meta_data.word_count === 'number' && ` · ${document.meta_data.word_count} ${document.meta_data.word_count === 1 ? 'word' : 'words'}`}
              {document.status === 'completed' && typeof document.meta_data.processing_seconds === 'number' &&
                ` · processed in ${document.meta_data.processing_seconds}s`}
            </p>
            <p className="workspace-muted mt-0.5 text-sm">Uploaded {formatDateTime(document.created_at)}</p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2 [&>.ws-status]:self-center">
          <DocumentStatusBadge document={document} />
          <div className="flex gap-1">
            {([
              { kind: 'rename', label: 'Rename', Icon: Pencil, disabled: false },
              { kind: 'reindex', label: 'Reindex', Icon: RefreshCw, disabled: !canReindexDocument(document) },
              { kind: 'delete', label: 'Delete', Icon: Trash2, disabled: false },
            ] as const).map(({ kind, label, Icon, disabled }) => <button key={kind} type="button"
              className={`ws-button document-row-action ${kind === 'delete' ? 'ws-danger' : ''}`}
              aria-label={`${label} ${document.filename}`} title={label} aria-haspopup="dialog" disabled={disabled}
              onClick={(event) => {
                event.currentTarget.focus()
                setDocumentAction({ id: document.id, kind })
              }}>
              <Icon size={17} aria-hidden />
            </button>)}
          </div>
        </div>
      </li>)}
      </ul>
    </div>}
    {documentAction && actionDocument && <DocumentActionDialog key={`${documentAction.id}:${documentAction.kind}`}
      auth={auth} document={actionDocument} kind={documentAction.kind} onClose={() => setDocumentAction(null)}
      onChanged={() => {
        if (documentAction.kind === 'delete') filenameFilter.current?.focus()
        library.reload()
      }} />}
    {refreshingDocuments && <div className="document-refresh-overlay" role="status" aria-label="Refreshing documents">
      <RefreshCw size={20} className="animate-spin" aria-hidden />
    </div>}
  </section>
}
