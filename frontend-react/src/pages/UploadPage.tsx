import { readChunkSettings } from '../utils/documentOptions'
import { useId, useRef, useState } from 'react'
import { Check, ChevronDown, CircleAlert, FileUp, LoaderCircle, X } from 'lucide-react'
import { Link, useSearchParams } from 'react-router-dom'
import { listRepositories, uploadDocuments } from '../api/documents'
import { ChunkSettings } from '../components/documents/ChunkSettings'
import { Empty, Loading, PageHeading, Problem } from '../components/workspace/Workspace'
import { useAuth } from '../context/useAuth'
import { useAction } from '../hooks/useAction'
import { useResource } from '../hooks/useResource'
import type { DocumentRecord, Repository } from '../types/document'
import { ApiError } from '../api/client'
import { formatFileSize } from '../utils/documentFormat'

const extensions = '.pdf,.docx,.pptx,.xlsx,.xls,.html,.htm,.eml,.txt,.md,.markdown,.csv,.zip,.png,.jpg,.jpeg,.tiff,.bmp,.gif'

type UploadItem = {
  file: File
  state: 'queued' | 'uploading' | 'accepted' | 'duplicate' | 'failed'
  progress: number
  document?: DocumentRecord
}

export function UploadPage() {
  const { authorization } = useAuth()
  const [params] = useSearchParams()
  const chunkSettingsDialog = useRef<HTMLDialogElement>(null)
  const chunkSettingsHeading = useId()
  const repositories = useResource(authorization ? 'repositories' : null, (signal) => listRepositories(authorization!, signal))
  const [selectedRepository, setRepository] = useState(params.get('repository') ?? '')
  const repository = repositories.data?.find((item) => item.id === selectedRepository) ?? repositories.data?.[0]
  const [files, setFiles] = useState<File[]>([])
  const [uploadItems, setUploadItems] = useState<UploadItem[]>([])
  const [result, setResult] = useState<{ documents: DocumentRecord[]; skipped: number }>()
  const action = useAction()

  function add(items: File[]) {
    setResult(undefined)
    setUploadItems([])
    setFiles((current) => [...current, ...items])
  }

  return <div className="workspace mx-auto w-full max-w-3xl">
    <PageHeading title="Upload documents" description="Add as many files as you need. They upload one at a time and are queued for processing."
      actions={<>
        <button className="ws-button" type="button" onClick={() => chunkSettingsDialog.current?.showModal()}>
          Chunking options
        </button>
        <Link to="/" className="ws-button">Back to library</Link>
      </>} />
    <Problem retry={repositories.reload}>{repositories.error}</Problem>
    {repositories.loading && <Loading>Loading repositories…</Loading>}
    {repositories.data?.length === 0 && <Empty><Link to="/">Create a repository</Link> before uploading.</Empty>}
    {repository && <form className="workspace-panel workspace-stack" onSubmit={(event) => {
      event.preventDefault()
      if (!authorization || !files.length) return
      const options = readChunkSettings(event.currentTarget)
      const selectedFiles = files
      setFiles([])
      setUploadItems(selectedFiles.map((file) => ({ file, state: 'queued', progress: 0 })))
      void action.run(async () => {
        setResult(undefined)
        const accepted: DocumentRecord[] = []
        const failures: string[] = []
        let skipped = 0

        for (const [index, file] of selectedFiles.entries()) {
          try {
            const documents = await uploadDocuments(authorization, [file], repository.id, options, (progress) => {
              const value = progress[0] ?? 0
              setUploadItems((current) => current.map((item, itemIndex) => itemIndex === index
                ? { ...item, state: value > 0 ? 'uploading' : item.state, progress: value }
                : item))
            })
            const document = documents[0]
            if (document) {
              accepted.push(document)
              setUploadItems((current) => current.map((item, itemIndex) => itemIndex === index
                ? { ...item, state: 'accepted', progress: 100, document }
                : item))
            } else {
              skipped += 1
              setUploadItems((current) => current.map((item, itemIndex) => itemIndex === index
                ? { ...item, state: 'duplicate', progress: 100 }
                : item))
            }
          } catch (error) {
            if (error instanceof ApiError && /all uploaded files were detected as duplicates/i.test(error.detail)) {
              skipped += 1
              setUploadItems((current) => current.map((item, itemIndex) => itemIndex === index
                ? { ...item, state: 'duplicate', progress: 100 }
                : item))
              continue
            }
            failures.push(file.name)
            setUploadItems((current) => current.map((item, itemIndex) => itemIndex === index
              ? { ...item, state: 'failed' }
              : item))
          }
        }

        setResult({ documents: accepted, skipped })
        if (failures.length) {
          throw new Error(`${failures.length} file${failures.length === 1 ? '' : 's'} failed to upload: ${failures.slice(0, 3).join(', ')}${failures.length > 3 ? ', …' : ''}`)
        }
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
      {!!files.length && <ul className="upload-file-list" aria-label="Files to upload">
        {files.map((file, index) => <li className="upload-selected-file" key={`${file.name}-${index}`}>
          <span className="upload-selected-file-details">
            <span className="upload-selected-file-name">{file.name}</span>
            <span className="upload-selected-file-size">· {formatFileSize(file.size)}</span>
          </span>
          <button className="ws-button upload-selected-file-remove" type="button" aria-label={`Remove ${file.name}`} disabled={action.busy}
            onClick={() => setFiles((current) => current.filter((_, position) => position !== index))}><X size={20} aria-hidden /></button>
        </li>)}
      </ul>}
      {!!uploadItems.length && <section className="upload-progress-panel" aria-label="Upload progress" aria-live="polite">
        <p className="upload-progress-summary">
          {uploadItems.filter((item) => item.state === 'accepted' || (item.state === 'uploading' && item.progress === 100)).length}
          {' '}of {uploadItems.length} uploaded
        </p>
        <ul className="upload-file-list" aria-label="Upload progress by file">
          {uploadItems.map((item, index) => <li className={`upload-progress-row ${item.state}`} key={`${item.file.name}-${index}`}>
            <div className="upload-progress-heading">
              <span className="upload-progress-name">
                {item.state === 'uploading' ? <LoaderCircle className="upload-progress-icon animate-spin" size={16} aria-hidden />
                  : item.state === 'failed' ? <CircleAlert className="upload-progress-icon text-rose-600" size={16} aria-hidden />
                    : item.state === 'accepted' ? <Check className="upload-progress-icon text-emerald-600" size={16} aria-hidden />
                      : <span className="upload-progress-icon" aria-hidden />}
                {item.document ? <Link to={`/documents/${item.document.id}`}>{item.file.name}</Link>
                  : <span>{item.file.name}</span>}
              </span>
              <span className="upload-progress-meta">
                {item.state === 'accepted' ? `Version ${item.document?.version ?? 1}` : <>
                  {formatFileSize(item.file.size)}
                  <span>{item.state === 'uploading' ? `${item.progress}%`
                    : item.state === 'duplicate' ? 'duplicate'
                      : item.state === 'failed' ? 'failed' : 'queued'}</span>
                </>}
              </span>
            </div>
            {item.state !== 'accepted' && <div className="upload-progress-track" role="progressbar" aria-label={`${item.file.name} upload progress`}
              aria-valuemin={0} aria-valuemax={100} aria-valuenow={item.state === 'duplicate' ? 100 : item.progress}>
              <div className={`upload-progress-fill ${item.state}`} style={{ width: `${item.state === 'duplicate' ? 100 : item.progress}%` }} />
            </div>}
          </li>)}
        </ul>
      </section>}
      <dialog ref={chunkSettingsDialog} className="workspace-panel workspace-dialog" aria-labelledby={chunkSettingsHeading}
        onCancel={(event) => {
          event.preventDefault()
          chunkSettingsDialog.current?.close()
        }}>
        <div className="workspace-stack">
          <header className="workspace-dialog-header items-center">
            <h2 id={chunkSettingsHeading}>Chunking options</h2>
            <button className="ws-button" type="button" onClick={() => chunkSettingsDialog.current?.close()}>Close</button>
          </header>
          <fieldset disabled={action.busy}>
            <ChunkSettings expanded />
          </fieldset>
        </div>
      </dialog>
      <Problem>{action.error}</Problem>
      <div className="workspace-actions">
        <button className="ws-button ws-primary" disabled={!files.length || action.busy}>{action.busy ? 'Uploading…' : 'Upload files'}</button>
        {result && <span role="status">{result.documents.length} queued{result.skipped > 0 && ` · ${result.skipped} duplicates skipped`}</span>}
      </div>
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
