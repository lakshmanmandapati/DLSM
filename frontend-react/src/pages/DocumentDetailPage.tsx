import { canReindexDocument, isProcessing, readChunkSettings } from '../utils/documentOptions'
import { useEffect, useRef, useState } from 'react'
import { Download, Eye } from 'lucide-react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { downloadFile, type Authorization } from '../api/client'
import { deleteDocument, fetchOriginal, getChunks, getDocument, reindexDocument, renameDocument } from '../api/documents'
import { ChunkSettings } from '../components/documents/ChunkSettings'
import { DocumentStatusBadge } from '../components/documents/DocumentStatusBadge'
import { Empty, Loading, PageHeading, Problem } from '../components/workspace/Workspace'
import { useAuth } from '../context/useAuth'
import { useAction } from '../hooks/useAction'
import { useResource } from '../hooks/useResource'
import type { DocumentRecord } from '../types/document'
import { formatDateTime, formatFileSize } from '../utils/documentFormat'

const textTypes = new Set(['txt', 'csv', 'md', 'markdown', 'html', 'htm', 'eml'])
const imageTypes = new Set(['png', 'jpg', 'jpeg', 'bmp', 'gif', 'tiff'])
const passageWindow = 11

export function DocumentDetailPage() {
  const { id } = useParams()
  const { authorization } = useAuth()
  return authorization && id ? <DocumentDetail key={id} auth={authorization} id={id} /> : null
}

function DocumentDetail({ auth, id }: { auth: Authorization; id: string }) {
  const resource = useResource(id, (signal) => getDocument(auth, id, signal), isProcessing)
  const action = useAction()
  const navigate = useNavigate()
  const [params, setParams] = useSearchParams()
  const [preview, setPreview] = useState(false)
  const document = resource.data
  const repository = document?.documents_repository_id
  const busyDocument = document ? isProcessing(document) : false
  const progress = document?.meta_data.progress
  const vision = document?.meta_data.vision
  const paused = document?.status === 'pending' && progress?.stage === 'paused'
  const around = params.get('chunk') ?? undefined
  const requestedStart = Number(params.get('start') || 0)
  const start = Number.isInteger(requestedStart) && requestedStart >= 0 && requestedStart <= 2_147_483_647 ? requestedStart : 0
  const page = Number(params.get('page') || 0)

  return <div className="workspace">
    <Link className="justify-self-start text-sm font-semibold" to={repository ? `/?repository=${repository}` : '/'}>← Document library</Link>
    <Problem retry={resource.reload}>{resource.error}</Problem>
    {resource.loading && <Loading>Loading document…</Loading>}
    {document && <>
      <PageHeading title={document.filename}
        description={`${document.file_type.toUpperCase()} · Version ${document.version} · ${formatFileSize(document.file_size)}`}
        actions={<>
          <button className="ws-button" type="button" disabled={document.meta_data.quarantined}
            onClick={() => setPreview((value) => !value)}><Eye size={16} />{preview ? 'Hide preview' : 'Preview original'}</button>
          <button className="ws-button ws-primary" type="button" disabled={action.busy || document.meta_data.quarantined}
            onClick={() => void action.run(async () => downloadFile(await fetchOriginal(auth, id), document.filename))}>
            <Download size={16} /> Download original
          </button>
        </>} />
      <Problem>{action.error}</Problem>
      {preview && <OriginalPreview auth={auth} document={document} page={page} />}
      <div className="workspace-split workspace-split-wide">
        <aside className="workspace-panel workspace-stack" aria-label="Document information">
          <div className="workspace-actions justify-between"><h2>Document information</h2><DocumentStatusBadge document={document} /></div>
          <dl className="text-sm">
            <div className="ws-row"><dt>Uploaded</dt><dd>{formatDateTime(document.created_at)}</dd></div>
            <div className="ws-row"><dt>Updated</dt><dd>{formatDateTime(document.updated_at)}</dd></div>
            <div className="ws-row"><dt>Processing attempts</dt><dd>{document.attempts}</dd></div>
            {typeof document.meta_data.page_count === 'number' && <div className="ws-row"><dt>Pages</dt><dd>{document.meta_data.page_count}</dd></div>}
            {typeof document.meta_data.word_count === 'number' && <div className="ws-row"><dt>Words</dt><dd>{document.meta_data.word_count}</dd></div>}
            {typeof document.meta_data.chunk_count === 'number' && <div className="ws-row"><dt>Chunks</dt><dd>{document.meta_data.chunk_count}</dd></div>}
          </dl>
          {vision && <div className="ws-details text-sm" aria-label="Vision processing">
            <h3 className="font-semibold">Vision processing</h3>
            <p>{vision.status === 'not_applicable' ? (vision.scope === 'diagrams' ? 'No eligible charts or diagrams detected' : 'No visual content detected') : vision.status === 'disabled' ? 'Disabled' : vision.status === 'completed' ? 'Completed' : vision.status === 'partial' ? 'Partially completed' : vision.status === 'skipped' ? 'Skipped' : 'Failed'}</p>
            {vision.model && <p className="workspace-muted">{vision.model}</p>}
            {vision.attempted + vision.skipped > 0 && <p>{vision.succeeded} captions · {vision.failed} failed · {vision.skipped} skipped</p>}
            {typeof vision.requests === 'number' && <p>{vision.requests} VLM requests</p>}
            {typeof vision.usage?.total_tokens === 'number' && <p>{vision.usage.total_tokens.toLocaleString()} reported tokens</p>}
            {vision.pages.filter((entry) => entry.reason).slice(0, 3).map((entry, index) =>
              <p key={`${entry.page}-${index}`} className="workspace-muted">Page {entry.page}{entry.type ? ` · ${entry.type}` : ''}: {entry.reason}</p>)}
          </div>}
          {busyDocument && <div className="text-sm" role="status">
            <p>{paused ? 'Paused, waiting to resume' : progress?.stage === 'embedding' ? 'Embedding passages' : progress?.stage === 'extracting' ? 'Extracting text' : 'Waiting for indexing'}</p>
            {progress?.stage === 'extracting' && typeof progress.pages_done === 'number' && <p>{progress.pages_done} segments processed</p>}
            {typeof progress?.total === 'number' && progress.total > 0 && progress.stage !== 'completed' &&
              <progress className="w-full"
                aria-label="Passages embedded"
                value={progress.embedded ?? 0}
                max={progress.total} />}
            {paused && progress?.resume_at && <p>Resumes {formatDateTime(progress.resume_at)}</p>}
          </div>}
          {document.error_message && (busyDocument
            ? <p className="workspace-muted text-sm">{document.error_message}</p>
            : <Problem>{document.error_message}</Problem>)}
          <details className="ws-details">
            <summary>Technical metadata</summary>
            <div className="workspace-muted mt-2 break-all text-xs">{document.id}</div>
            <pre className="ws-copy mt-2 max-h-72 overflow-y-auto text-xs">{JSON.stringify(document.meta_data, null, 2)}</pre>
          </details>
          <details className="ws-details">
            <summary>Manage document</summary>
            <div className="workspace-stack mt-3">
              <form className="workspace-stack" onSubmit={(event) => {
                event.preventDefault()
                const filename = String(new FormData(event.currentTarget).get('filename')).trim()
                if (filename) void action.run(async () => {
                  resource.replace(await renameDocument(auth, id, filename))
                  resource.reload()
                })
              }}>
                <label className="ws-field">Filename<input defaultValue={document.filename} name="filename" required maxLength={255} /></label>
                <button className="ws-button" disabled={action.busy}>Rename document</button>
              </form>
              <form className="workspace-stack" onSubmit={(event) => {
                event.preventDefault()
                const options = readChunkSettings(event.currentTarget)
                void action.run(async () => {
                  resource.replace(await reindexDocument(auth, id, options))
                  resource.reload()
                })
              }}>
                <fieldset disabled={action.busy || !canReindexDocument(document)} className="workspace-stack">
                  <ChunkSettings defaults={document.meta_data} />
                  <button className="ws-button">Reindex document</button>
                </fieldset>
              </form>
              <button className="ws-button ws-danger" disabled={action.busy} onClick={() => {
                if (window.confirm(`Delete “${document.filename}” and its extracted passages?`)) {
                  void action.run(async () => {
                    await deleteDocument(auth, id)
                    navigate(`/?repository=${repository}`, { replace: true })
                  })
                }
              }}>Delete document</button>
            </div>
          </details>
        </aside>
        <section className="workspace-panel workspace-stack" aria-label="Extracted content">
          <h2>Extracted passages</h2>
          {document.status === 'completed' || (around && !document.meta_data.quarantined)
            ? <Passages auth={auth} document={document} around={around} start={start}
                onBrowse={(index) => setParams(index === 0 ? {} : { start: String(index) })} />
            : <Empty>{busyDocument ? 'Extracted passages will appear when indexing finishes.' : 'No indexed passages are available.'}</Empty>}
        </section>
      </div>
    </>}
  </div>
}

function Passages({ auth, document, around, start, onBrowse }: {
  auth: Authorization; document: DocumentRecord; around?: string; start: number; onBrowse: (index: number) => void
}) {
  const chunks = useResource(`${document.id}:${document.updated_at}:${around ?? start}`, (signal) =>
    getChunks(auth, document.id, around ? { around } : { start }, signal))
  const first = chunks.data?.[0]?.chunk_index
  const last = chunks.data?.at(-1)?.chunk_index
  const total = document.meta_data.chunk_count
  const archived = chunks.data?.some((chunk) => chunk.archived) ?? false
  const hasNext = last !== undefined && (typeof total === 'number' ? last + 1 < total
    : around ? (chunks.data?.find((chunk) => chunk.id === around)?.chunk_index ?? last) + 5 === last
      : chunks.data?.length === passageWindow)

  useEffect(() => {
    if (around && chunks.data?.some((chunk) => chunk.id === around)) {
      window.document.getElementById(`chunk-${around}`)?.scrollIntoView({ block: 'nearest' })
    }
  }, [around, chunks.data])

  return <div className="conversation-scrollbar max-h-[70vh] overflow-y-auto pr-2" role="region" aria-label="Extracted passages list">
    <Problem retry={chunks.reload}>{chunks.error}</Problem>
    {chunks.loading && <Loading>Loading passages…</Loading>}
    {archived && <p className="workspace-muted text-sm">Showing the cited passages from an earlier index of this document.</p>}
    {chunks.data?.length === 0 && <Empty>No passages were found in this range.</Empty>}
    {chunks.data?.map((chunk) => <article key={chunk.id} id={`chunk-${chunk.id}`}
      className={`workspace-panel ${around === chunk.id ? 'ws-selected' : 'workspace-tint'}`}>
      <h3 className="mb-1">{around === chunk.id && 'Cited passage · '}Passage {chunk.chunk_index + 1}{chunk.page_number !== null && ` · Page ${chunk.page_number}`}</h3>
      <p className="ws-copy text-sm">{chunk.content}</p>
    </article>)}
    <div className="workspace-actions mt-2">
      {Boolean(around || start) && <button className="ws-button" type="button" onClick={() => onBrowse(0)}>{archived ? 'Browse current passages' : 'From beginning'}</button>}
      {!archived && (first ?? 0) > 0 && <button className="ws-button" type="button" onClick={() => onBrowse(Math.max(0, first! - passageWindow))}>Previous passages</button>}
      {!archived && hasNext && <button className="ws-button" type="button" onClick={() => onBrowse(last! + 1)}>Next passages</button>}
    </div>
  </div>
}

function OriginalPreview({ auth, document, page }: { auth: Authorization; document: DocumentRecord; page: number }) {
  const { id, file_type: type, filename } = document
  const text = textTypes.has(type)
  const visual = type === 'pdf' || imageTypes.has(type)
  const file = useResource(text || visual ? id : null, async (signal) => {
    const blob = await fetchOriginal(auth, id, signal)
    return { blob, text: text ? await blob.slice(0, 100_000).text() : undefined }
  })
  return <section className="workspace-panel workspace-stack">
    <h2>Original preview</h2>
    <Problem retry={file.reload}>{file.error}</Problem>
    {file.loading && <Loading>Loading original…</Loading>}
    {!text && !visual && <p className="workspace-muted text-sm">Download the original to open this format in a compatible app, or read the extracted passages below.</p>}
    {file.data?.text !== undefined && <>
      {file.data.blob.size > 100_000 && <p className="workspace-muted text-sm">Showing the first 100 KB. Download the original for the full file.</p>}
      <pre className="ws-copy max-h-100 overflow-auto text-sm">{file.data.text}</pre>
    </>}
    {visual && file.data && <OriginalMedia blob={file.data.blob} type={type} filename={filename} page={page} />}
  </section>
}

function OriginalMedia({ blob, type, filename, page }: { blob: Blob; type: string; filename: string; page: number }) {
  const frame = useRef<HTMLIFrameElement>(null)
  const image = useRef<HTMLImageElement>(null)
  const [imageUnavailable, setImageUnavailable] = useState(false)
  useEffect(() => {
    const element = frame.current ?? image.current
    if (!element) return
    const url = URL.createObjectURL(blob)
    element.src = url + (type === 'pdf' && page > 0 ? `#page=${page}` : '')
    return () => URL.revokeObjectURL(url)
  }, [blob, type, page])

  if (type === 'pdf') {
    return <iframe ref={frame} className="h-[65vh] w-full" title={`Preview of ${filename}`} />
  }
  return <>
    <img ref={image} className="mx-auto max-h-[65vh] max-w-full object-contain" alt={`Preview of ${filename}`}
      hidden={imageUnavailable} onError={() => setImageUnavailable(true)} />
    {imageUnavailable && <p className="workspace-muted text-sm">This browser cannot preview this image. Use Download original.</p>}
  </>
}
