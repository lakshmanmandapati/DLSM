import { readChunkSettings } from '../utils/documentOptions'
import { useId, useRef, useState } from 'react'
import { Check, ChevronDown, FileUp, X } from 'lucide-react'
import { Link, useSearchParams } from 'react-router-dom'
import { listRepositories, uploadDocuments } from '../api/documents'
import { ChunkSettings } from '../components/documents/ChunkSettings'
import { Empty, Loading, PageHeading, Problem } from '../components/workspace/Workspace'
import { useAuth } from '../context/useAuth'
import { useAction } from '../hooks/useAction'
import { useResource } from '../hooks/useResource'
import type { DocumentRecord, Repository } from '../types/document'
import { formatFileSize } from '../utils/documentFormat'

const extensions = '.pdf,.docx,.pptx,.xlsx,.xls,.html,.htm,.eml,.txt,.md,.markdown,.csv,.zip,.png,.jpg,.jpeg,.tiff,.bmp,.gif'

export function UploadPage() {
  const { authorization } = useAuth()
  const [params] = useSearchParams()
  const repositories = useResource(authorization ? 'repositories' : null, (signal) => listRepositories(authorization!, signal))
  const [selectedRepository, setRepository] = useState(params.get('repository') ?? '')
  const repository = repositories.data?.find((item) => item.id === selectedRepository) ?? repositories.data?.[0]
  const [files, setFiles] = useState<File[]>([])
  const [result, setResult] = useState<{ documents: DocumentRecord[]; skipped: number }>()
  const action = useAction()

  function add(items: File[]) {
    setResult(undefined)
    setFiles((current) => [...current, ...items])
  }

  return <div className="workspace mx-auto w-full max-w-3xl">
    <PageHeading title="Upload documents" description="Add files to a repository so their contents can be searched and cited."
      actions={<Link to="/" className="ws-button">Back to library</Link>} />
    <Problem retry={repositories.reload}>{repositories.error}</Problem>
    {repositories.loading && <Loading>Loading repositories…</Loading>}
    {repositories.data?.length === 0 && <Empty><Link to="/">Create a repository</Link> before uploading.</Empty>}
    {repository && <form className="workspace-panel workspace-stack" onSubmit={(event) => {
      event.preventDefault()
      if (!authorization || !files.length) return
      const options = readChunkSettings(event.currentTarget)
      void action.run(async () => {
        setResult(undefined)
        const accepted = await uploadDocuments(authorization, files, repository.id, options)
        setResult({ documents: accepted, skipped: files.length - accepted.length })
        setFiles([])
      })
    }}>
      <UploadRepositoryDropdown repositories={repositories.data ?? []} selected={repository}
        onChange={setRepository} disabled={action.busy} />
      <div className="workspace-empty" onDragOver={(event) => event.preventDefault()} onDrop={(event) => {
        event.preventDefault()
        if (!action.busy) add(Array.from(event.dataTransfer.files))
      }}>
        <FileUp className="mx-auto mb-2" size={26} aria-hidden />
        <label className="ws-field mx-auto max-w-sm">Drop files here or choose files
          <input aria-label="Choose files" type="file" multiple accept={extensions} disabled={action.busy} onChange={(event) => {
            add(Array.from(event.target.files ?? []))
            event.target.value = ''
          }} />
        </label>
        <p className="mt-2 text-xs">PDF, Office, text, email, images, and ZIP archives</p>
      </div>
      {!!files.length && <ul aria-label="Files to upload">
        {files.map((file, index) => <li className="ws-row" key={`${file.name}-${index}`}>
          <span>{file.name} <span className="workspace-muted text-sm">· {formatFileSize(file.size)}</span></span>
          <button className="ws-button" type="button" aria-label={`Remove ${file.name}`} disabled={action.busy}
            onClick={() => setFiles((current) => current.filter((_, position) => position !== index))}><X size={15} /></button>
        </li>)}
      </ul>}
      <fieldset disabled={action.busy}><ChunkSettings /></fieldset>
      <Problem>{action.error}</Problem>
      <div className="workspace-actions">
        <button className="ws-button ws-primary" disabled={!files.length || action.busy}>{action.busy ? 'Uploading…' : 'Upload files'}</button>
        {result && <span role="status">{result.documents.length} queued{result.skipped > 0 && ` · ${result.skipped} duplicates skipped`}</span>}
      </div>
      {result && <ul aria-label="Accepted documents">
        {result.documents.map((document) => <li className="ws-row" key={document.id}>
          <Link to={`/documents/${document.id}`}>{document.filename}</Link>
          <span className="workspace-muted text-sm">Version {document.version}</span>
        </li>)}
      </ul>}
    </form>}
  </div>
}

function UploadRepositoryDropdown({ repositories, selected, onChange, disabled }: {
  repositories: Repository[]; selected: Repository; onChange: (id: string) => void; disabled: boolean
}) {
  const [expanded, setExpanded] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null)
  const listId = useId()
  const open = expanded && !disabled

  function closeAndFocusTrigger() {
    setExpanded(false)
    trigger.current?.focus()
  }

  return <div className="ws-field relative"
    onBlur={(event) => {
      if (!event.currentTarget.contains(event.relatedTarget)) setExpanded(false)
    }}
    onKeyDown={(event) => {
      if (open && event.key === 'Escape') {
        event.preventDefault()
        closeAndFocusTrigger()
      }
    }}>
    <span>Repository</span>
    <button ref={trigger} type="button" className="ws-button upload-repository-trigger"
      aria-label={`Repository: ${selected.name}`} aria-expanded={open} aria-controls={listId} disabled={disabled}
      onClick={(event) => {
        event.currentTarget.focus()
        setExpanded(!open)
      }}>
      <span className="truncate">{selected.name}</span>
      <ChevronDown size={16} className="shrink-0" aria-hidden />
    </button>
    <ul id={listId} hidden={!open} tabIndex={-1} aria-label="Repositories" className="upload-repository-list">
      {repositories.map((repository) => <li key={repository.id}>
        <button type="button" className="upload-repository-option" aria-current={repository.id === selected.id ? 'true' : undefined}
          onMouseDown={(event) => event.currentTarget.focus()}
          onClick={() => {
            onChange(repository.id)
            closeAndFocusTrigger()
          }}>
          <span>{repository.name}</span>
          {repository.id === selected.id && <Check size={16} className="shrink-0" aria-hidden />}
        </button>
      </li>)}
    </ul>
  </div>
}
