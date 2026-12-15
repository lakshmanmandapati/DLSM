import { useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import type { Authorization } from '../api/client'
import { listDocuments, listRepositories, searchDocuments } from '../api/documents'
import { DocumentSelection } from '../components/documents/DocumentSelection'
import { Empty, Loading, PageHeading, Problem, RepositorySelect } from '../components/workspace/Workspace'
import { useAuth } from '../context/useAuth'
import { useAction } from '../hooks/useAction'
import { useResource } from '../hooks/useResource'
import type { Repository, SearchResponse } from '../types/document'
import { isProcessing } from '../utils/documentOptions'
import { sourceHref } from '../utils/source'

export function SearchPage() {
  const { authorization } = useAuth()
  const [params, setParams] = useSearchParams()
  const repositories = useResource(authorization ? 'repositories' : null, (signal) => listRepositories(authorization!, signal))
  const requested = params.get('repository') ?? ''
  const repository = repositories.data?.some((item) => item.id === requested) ? requested : ''

  return <div className="workspace">
    <PageHeading title="Search document content" description="Find relevant passages and open them in their source documents." />
    <Problem retry={repositories.reload}>{repositories.error}</Problem>
    {repositories.loading && <Loading>Loading repositories…</Loading>}
    {repositories.data && authorization && <>
      <div className="workspace-panel">
        <RepositorySelect optional repositories={repositories.data} value={repository} onChange={(value) => setParams(value ? { repository: value } : {})} />
      </div>
      <SearchForm key={repository} auth={authorization} repository={repository} repositories={repositories.data} />
    </>}
  </div>
}

function SearchForm({ auth, repository, repositories }: { auth: Authorization; repository: string; repositories: Repository[] }) {
  const [documentsOpen, setDocumentsOpen] = useState(false)
  const [selected, setSelected] = useState<string[]>([])
  const [result, setResult] = useState<SearchResponse>()
  const controller = useRef<AbortController | null>(null)
  const action = useAction()
  const ids = repository ? [repository] : repositories.map((item) => item.id)
  const documents = useResource(documentsOpen ? ids.join(',') : null, async (signal) => {
    return (await Promise.all(ids.map((id) => listDocuments(auth, id, signal)))).flat()
  }, (items) => items.some(isProcessing))

  useEffect(() => () => controller.current?.abort(), [])

  return <>
    <form className="workspace-panel workspace-stack" onSubmit={(event) => {
      event.preventDefault()
      const form = new FormData(event.currentTarget)
      const query = String(form.get('query')).trim()
      if (!query) return
      const topK = String(form.get('top_k') ?? '')
      const minScore = String(form.get('min_score') ?? '')
      void action.run(async () => {
        const request = new AbortController()
        controller.current = request
        try {
          setResult(await searchDocuments(auth, {
            query, documents_repository_id: repository || undefined,
            document_id: selected.length === 1 ? selected[0] : undefined,
            document_ids: selected.length > 1 ? selected : undefined,
            top_k: topK ? Number(topK) : undefined, min_score: minScore ? Number(minScore) : undefined,
          }, request.signal))
        } finally {
          controller.current = null
        }
      })
    }}>
      <label className="ws-field">Search query<input name="query" type="search" maxLength={2000} placeholder="Search for a phrase or describe what you need" required /></label>
      <details className="ws-details" onToggle={(event) => { if (event.currentTarget.open) setDocumentsOpen(true) }}>
        <summary>Search options{selected.length > 0 && ` · ${selected.length} selected`}</summary>
        <div className="workspace-fields mt-3">
          <label className="ws-field">Maximum results<input name="top_k" type="number" min="1" max="50" placeholder="Server default" /></label>
          <label className="ws-field">Minimum similarity<input name="min_score" type="number" min="0" max="1" step="any" placeholder="Server default" /></label>
        </div>
        {documents.loading && <Loading>Loading indexed documents…</Loading>}
        <Problem retry={documents.reload}>{documents.error}</Problem>
        {documents.data && <div className="mt-3"><DocumentSelection documents={documents.data.filter((document) => document.status === 'completed')}
          selected={selected} setSelected={setSelected} disabled={action.busy} /></div>}
      </details>
      <Problem>{action.error}</Problem>
      <div className="workspace-actions"><button className="ws-button ws-primary" disabled={action.busy}>{action.busy ? 'Searching…' : 'Search content'}</button></div>
    </form>
    {result && <section className="workspace-panel workspace-stack">
      <h2>{result.count} {result.count === 1 ? 'result' : 'results'} for “{result.query}”</h2>
      <p className="workspace-muted text-sm">Search took {result.took_seconds.toFixed(2)} seconds</p>
      {!result.results.length && <Empty>No matching passages. Try changing the query or document scope.</Empty>}
      {result.results.map((match) => <article className="workspace-panel workspace-tint" key={match.chunk_id}>
        <Link className="font-semibold" to={sourceHref(match.document_id, match.chunk_id, match.page_number)}>{match.filename}</Link>
        <p className="workspace-muted text-sm">Passage {match.chunk_index + 1}{match.page_number !== null && ` · Page ${match.page_number}`} · Score {match.score.toFixed(2)}
          {match.match_type && ` · ${match.match_type}`}{match.rerank_score != null && ` · Rerank ${match.rerank_score.toFixed(2)}`}</p>
        <p className="ws-copy mt-2 text-sm">{match.content}</p>
      </article>)}
    </section>}
  </>
}
