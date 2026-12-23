import { useEffect, useRef, useState, type RefObject } from 'react'
import { ExternalLink, X } from 'lucide-react'
import { Link } from 'react-router-dom'
import { getDocument, GlobalWorkerOptions, ResponseException, type PDFDocumentLoadingTask, type PDFDocumentProxy, type RenderTask } from 'pdfjs-dist'
import workerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url'
import { API_BASE_URL, type Authorization } from '../../api/client'
import { getDocument as getDocumentRecord } from '../../api/documents'
import type { CitedPdfDocument, CitedPdfPage } from '../../utils/citedPdfPages'
import { sourceHref } from '../../utils/source'
import { Loading, Problem } from '../workspace/Workspace'

GlobalWorkerOptions.workerSrc = workerUrl
const assets = new URL(`${import.meta.env.BASE_URL}pdfjs/`, window.location.origin).href

export function CitedPdfCanvas({ auth, groups, onClose }: {
  auth: Authorization; groups: CitedPdfDocument[]; onClose: () => void
}) {
  const count = groups.reduce((total, group) => total + group.pages.length, 0)
  return <aside id="ask-cited-pages" className="ask-pdf-panel" aria-label="Cited PDF pages">
    <header className="ask-pdf-panel-header">
      <div><h2>Cited pages</h2><p>{count} {count === 1 ? 'page' : 'pages'} from {groups.length} {groups.length === 1 ? 'PDF' : 'PDFs'}</p></div>
      <button className="ask-icon" type="button" title="Close cited pages" aria-label="Close cited pages" onClick={onClose}><X size={19} aria-hidden /></button>
    </header>
    <div className="ask-pdf-pages">
      {groups.map((group) => <PdfGroup key={group.id} auth={auth} group={group} />)}
    </div>
  </aside>
}

function useVisible(target: RefObject<HTMLElement | null>, once = false) {
  const [visible, setVisible] = useState(false)
  useEffect(() => {
    const element = target.current
    if (!element) return
    const observer = new IntersectionObserver(([entry]) => {
      setVisible(entry.isIntersecting)
      if (once && entry.isIntersecting) observer.disconnect()
    }, { rootMargin: '240px' })
    observer.observe(element)
    return () => observer.disconnect()
  }, [target, once])
  return visible
}

function PdfGroup({ auth, group }: { auth: Authorization; group: CitedPdfDocument }) {
  const container = useRef<HTMLElement>(null)
  const started = useVisible(container, true)
  const [attempt, setAttempt] = useState(0)
  return <section ref={container} className="ask-pdf-group" aria-label={group.filename}>
    <h3 title={group.filename}>{group.filename}</h3>
    {started
      ? <PdfDocument key={attempt} auth={auth} group={group} retry={() => setAttempt((value) => value + 1)} refresh={attempt > 0} />
      : group.pages.map((page) => <PdfPageCard key={page.pageNumber} page={page} filename={group.filename} />)}
  </section>
}

function PdfDocument({ auth, group, retry, refresh }: {
  auth: Authorization; group: CitedPdfDocument; retry: () => void; refresh: boolean
}) {
  const [pdf, setPdf] = useState<PDFDocumentProxy>()
  const [error, setError] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    let task: PDFDocumentLoadingTask | undefined

    async function load(token: string): Promise<PDFDocumentProxy> {
      task = getDocument({
        url: `${API_BASE_URL}/documents/${group.id}/preview`,
        httpHeaders: { Authorization: `Bearer ${token}` },
        disableStream: true,
        disableAutoFetch: true,
        cMapUrl: `${assets}cmaps/`,
        standardFontDataUrl: `${assets}standard_fonts/`,
        wasmUrl: `${assets}wasm/`,
        iccUrl: `${assets}iccs/`,
      })
      return task.promise
    }

    async function open() {
      // The usual API client refreshes an expired token before a manual retry.
      if (refresh) await getDocumentRecord(auth, group.id, controller.signal)
      controller.signal.throwIfAborted()
      const token = auth.token()
      if (!token) throw new Error('Sign in again to preview this PDF.')
      try {
        return await load(token)
      } catch (reason) {
        if (controller.signal.aborted || !(reason instanceof ResponseException) || reason.status !== 401) throw reason
        await task?.destroy().catch(() => {})
        const renewed = await auth.recover(token)
        controller.signal.throwIfAborted()
        if (!renewed) throw new Error('Sign in again to preview this PDF.')
        return load(renewed)
      }
    }

    queueMicrotask(() => {
      if (controller.signal.aborted) return
      void open().then((document) => {
        if (!controller.signal.aborted) setPdf(document)
      }).catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : 'Could not open this PDF.')
      })
    })
    return () => {
      controller.abort()
      void task?.destroy().catch(() => {})
    }
  }, [auth, group.id, refresh])

  return <>
    <Problem retry={retry}>{error}</Problem>
    {group.pages.map((page) => <PdfPageCard key={page.pageNumber} page={page} filename={group.filename}
      pdf={pdf} failed={Boolean(error)} retry={retry} />)}
  </>
}

function PdfPageCard({ page, filename, pdf, failed, retry }: {
  page: CitedPdfPage; filename: string; pdf?: PDFDocumentProxy; failed?: boolean; retry?: () => void
}) {
  const container = useRef<HTMLDivElement>(null)
  const visible = useVisible(container)
  const [ratio, setRatio] = useState(0.707)
  const citation = page.citations[0]
  return <article className="ask-pdf-card" aria-label={`${filename}, page ${page.pageNumber}`}>
    <div className="ask-pdf-card-header">
      <div><strong>Page {page.pageNumber}</strong><span>{page.citations.map((source) => `[${source.number}]`).join(' ')}</span></div>
      <Link className="ask-icon" to={sourceHref(citation.document_id, citation.chunk_id, citation.page_number)}
        title="Open in document" aria-label={`Open ${filename}, page ${page.pageNumber} in document`}><ExternalLink size={16} aria-hidden /></Link>
    </div>
    <div ref={container} className="ask-pdf-paper" style={{ aspectRatio: ratio }}>
      {!failed && (pdf && visible
        ? <PdfPageImage pdf={pdf} pageNumber={page.pageNumber} filename={filename} onRatio={setRatio} retry={retry} />
        : <Loading>Loading page…</Loading>)}
      {failed && <span className="workspace-muted text-sm">Page unavailable</span>}
    </div>
  </article>
}

function PdfPageImage({ pdf, pageNumber, filename, onRatio, retry }: {
  pdf: PDFDocumentProxy; pageNumber: number; filename: string; onRatio: (ratio: number) => void; retry?: () => void
}) {
  const host = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)
  const [result, setResult] = useState<{ width: number; error?: string }>()

  useEffect(() => {
    const element = host.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)))
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    if (width <= 0) return
    let active = true
    let renderTask: RenderTask | undefined
    let canvas: HTMLCanvasElement | undefined

    async function render() {
      const page = await pdf.getPage(pageNumber)
      if (!active) return
      const base = page.getViewport({ scale: 1 })
      const viewport = page.getViewport({ scale: width / base.width })
      onRatio(base.width / base.height)
      const scale = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(8_000_000 / (viewport.width * viewport.height)))
      canvas = document.createElement('canvas')
      canvas.width = Math.max(1, Math.floor(viewport.width * scale))
      canvas.height = Math.max(1, Math.floor(viewport.height * scale))
      canvas.setAttribute('role', 'img')
      canvas.setAttribute('aria-label', `${filename}, original page ${pageNumber}`)
      const context = canvas.getContext('2d')
      if (!context) throw new Error('Canvas rendering is unavailable.')
      renderTask = page.render({ canvas, canvasContext: context, viewport, transform: [scale, 0, 0, scale, 0, 0] })
      await renderTask.promise
      if (active) {
        host.current?.replaceChildren(canvas)
        setResult({ width })
      }
    }

    void render().catch((reason: unknown) => {
      if (active) setResult({ width, error: reason instanceof Error ? reason.message : 'Could not render this page.' })
    })
    return () => {
      active = false
      renderTask?.cancel()
      canvas?.remove()
    }
  }, [pdf, pageNumber, filename, width, onRatio])

  return <>
    <div ref={host} className="ask-pdf-image" />
    {result?.width !== width || !result ? <Loading>Rendering page…</Loading>
      : result.error ? <Problem retry={retry}>{result.error}</Problem> : null}
  </>
}
