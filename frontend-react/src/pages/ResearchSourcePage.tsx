import { ArrowLeft, ChevronLeft, ChevronRight } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { ApiError } from '../api/client'
import { getResearchCitation, getVersionPage } from '../api/research'
import { useAuth } from '../context/useAuth'
import type { SourceWindow } from '../types/research'

const button = 'inline-flex items-center gap-1 rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50'
const windowSize = 12_000

function CanonicalText({ source }: { source: SourceWindow }) {
  if (!source.text) {
    return <p className="text-sm text-slate-700">{source.status === 'unreadable' ? 'This page is unreadable.' : 'No text was extracted from this page.'}</p>
  }
  const span = source.citation
  const characters = Array.from(source.text)
  const start = span ? span.start_offset - source.offset : -1
  const end = span ? span.end_offset - source.offset : -1
  const marked = characters.slice(start, end).join('')
  return (
    <p className="whitespace-pre-wrap break-words text-sm leading-relaxed text-slate-800">
      {span && start >= 0 && end <= characters.length && marked === span.quote ? (
        <>{characters.slice(0, start).join('')}<mark className="rounded-sm bg-amber-200 text-slate-900">{marked}</mark>{characters.slice(end).join('')}</>
      ) : source.text}
    </p>
  )
}

export function ResearchSourcePage() {
  const { accessToken } = useAuth()
  const { id = '', version = '', page = '' } = useParams()
  const [query, setQuery] = useSearchParams()
  const runId = query.get('run')
  const citation = query.get('evidence')
  const answerPage = Number(query.get('result') ?? 1)
  const rawOffset = query.get('offset')
  const offset = rawOffset === null ? null : Number(rawOffset)
  const [retry, setRetry] = useState(0)
  const loadKey = JSON.stringify([id, version, page, runId, answerPage, citation, offset, retry])
  const [loaded, setLoaded] = useState<{ key: string; source?: SourceWindow; problem?: string } | null>(null)
  const source = loaded?.key === loadKey ? loaded.source : null
  const problem = loaded?.key === loadKey ? loaded.problem : null

  useEffect(() => {
    if (!accessToken) return
    const controller = new AbortController()
    const { signal } = controller
    async function load(token: string) {
      try {
        const found = runId && citation
          ? await getResearchCitation(token, runId, answerPage, citation, offset, signal)
          : await getVersionPage(token, id, version, page, offset ?? 0, signal)
        if (signal.aborted) return
        if (String(found.document_id) !== id || String(found.version_id) !== version || String(found.page_number) !== page) {
          setLoaded({ key: loadKey, problem: 'The citation does not match this document version and page.' })
          return
        }
        setLoaded({ key: loadKey, source: found })
      } catch (error) {
        if (!signal.aborted) setLoaded({
          key: loadKey, problem: error instanceof ApiError ? error.detail : 'The source could not be loaded.',
        })
      }
    }
    void load(accessToken)
    return () => controller.abort()
  }, [accessToken, answerPage, citation, id, loadKey, offset, page, runId, version])

  function showOffset(next: number | null) {
    setQuery((current) => {
      const params = new URLSearchParams(current)
      if (next === null) params.delete('offset')
      else params.set('offset', String(next))
      return params
    })
  }

  return (
    <div className="space-y-4">
      <Link to={runId ? '/intelligence' : `/documents/${encodeURIComponent(id)}`}
        className="inline-flex items-center gap-2 text-sm font-semibold text-indigo-700 hover:underline">
        <ArrowLeft size={16} aria-hidden /> {runId ? 'Back to research' : 'Back to document'}
      </Link>
      <header>
        <h1 className="break-words text-2xl font-semibold tracking-tight text-slate-900">{source?.document_name ?? 'Source page'}</h1>
        <p className="mt-1 text-sm text-slate-600">
          Page {page} · {source ? `Version ${source.version_number} (ID ${version})` : `Version ID ${version}`}
        </p>
      </header>
      {problem && (
        <div role="alert" className="space-y-2 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">
          <p>{problem}</p>
          <button type="button" className="font-semibold underline" onClick={() => setRetry((value) => value + 1)}>Retry source</button>
        </div>
      )}
      {!source && !problem && <p role="status" className="text-sm text-slate-600">Loading source page…</p>}
      {source && (
        <>
          {source.citation && (
            <section className="rounded-xl border border-indigo-100 bg-indigo-50/60 p-4" aria-label="Cited excerpt">
              <h2 className="text-sm font-semibold text-slate-900">Cited excerpt</h2>
              <blockquote className="mt-1 whitespace-pre-wrap break-words text-sm leading-relaxed text-slate-800">{source.citation.quote}</blockquote>
            </section>
          )}
          <article className="space-y-3 rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-base font-semibold text-slate-900">Extracted page text</h2>
              {source.total_characters > 0 && <p className="text-xs tabular-nums text-slate-600">
                Characters {source.offset + 1}–{source.offset + Array.from(source.text).length} of {source.total_characters}
              </p>}
            </div>
            <CanonicalText source={source} />
            {source.total_characters > windowSize && (
              <nav aria-label="Source text navigation" className="flex flex-wrap gap-2 border-t border-slate-100 pt-3">
                <button type="button" className={button} disabled={source.offset === 0}
                  onClick={() => showOffset(Math.max(0, source.offset - windowSize))}><ChevronLeft size={16} aria-hidden /> Earlier text</button>
                {source.citation && offset !== null && <button type="button" className={button} onClick={() => showOffset(null)}>Show cited excerpt</button>}
                <button type="button" className={button} disabled={source.offset + windowSize >= source.total_characters}
                  onClick={() => showOffset(source.offset + windowSize)}>Later text <ChevronRight size={16} aria-hidden /></button>
              </nav>
            )}
          </article>
        </>
      )}
    </div>
  )
}
