import { useState } from 'react'
import { useParams } from 'react-router-dom'
import { getPublicShare, listShares, shareLabels, type ShareKind } from '../api/shares'
import { AnswerMarkdown } from '../components/research/AnswerMarkdown'
import { ConfidenceBadge } from '../components/research/Answer'
import { ShareList } from '../components/workspace/SharePanel'
import { Empty, Loading, PageHeading, Problem } from '../components/workspace/Workspace'
import { useAuth } from '../context/useAuth'
import { useResource } from '../hooks/useResource'
import { formatDateTime } from '../utils/documentFormat'

export function SharesPage() {
  const { authorization } = useAuth()
  const [kind, setKind] = useState<ShareKind | ''>('')
  const results = useResource(authorization ? kind : null, (signal) => listShares(authorization!, { kind: kind || undefined }, signal))
  return <div className="workspace">
    <PageHeading title="Share links" description="Review public links, see their usage, and revoke access." />
    <section className="workspace-panel workspace-stack">
      <label className="ws-field">Link type<select value={kind} onChange={(event) => setKind(event.target.value as ShareKind | '')}>
        <option value="">All share links</option>
        {Object.entries(shareLabels).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
      </select></label>
      <Problem retry={results.reload}>{results.error}</Problem>
      {results.loading && <Loading>Loading share links…</Loading>}
      {authorization && results.data && <ShareList auth={authorization} links={results.data} onChange={results.reload} />}
    </section>
  </div>
}

export function PublicSharePage() {
  const { token } = useParams()
  const shared = useResource(token ?? null, (signal) => getPublicShare(token!, signal))
  const item = shared.data
  return <main className="workspace mx-auto max-w-4xl px-4 py-8 sm:px-6">
    <meta name="robots" content="noindex,nofollow" />
    <PageHeading title={item?.title ?? 'Shared link'}
      description={item ? `Shared ${shareLabels[item.kind].toLowerCase()}${item.expires_at ? ` · Expires ${formatDateTime(item.expires_at)}` : ''}` : undefined} />
    <Problem retry={shared.reload}>{shared.error}</Problem>
    {shared.loading && <Loading>Opening shared link…</Loading>}
    {item?.kind === 'documents_repository' && <section className="workspace-panel workspace-stack">
      <h2>Documents</h2>
      {item.documents.length ? <ul>{item.documents.map((document, index) => <li className="ws-row" key={index}>
        <span className="font-medium">{document.filename}</span>
        <span className="workspace-muted text-sm">{document.file_type.toUpperCase()}
          {document.page_count != null && ` · ${document.page_count} pages`}
          {document.word_count != null && ` · ${document.word_count} words`}</span>
      </li>)}</ul> : <Empty>No indexed documents are available in this repository.</Empty>}
    </section>}
    {item?.messages.map((message, index) => <article className="workspace-panel workspace-stack" key={index}>
      <h2>{message.role === 'assistant' ? 'Assistant' : 'Question'}</h2>
      {message.role === 'assistant' ? <AnswerMarkdown content={message.content} /> : <p className="ws-copy">{message.content}</p>}
      {message.confidence && <ConfidenceBadge confidence={message.confidence} />}
      {!!message.citations.length && <details className="ws-details">
        <summary>Sources ({message.citations.length})</summary>
        <ol>{message.citations.map((citation, position) => <li className="ws-row" key={position}>
          <div><p>{citation.number != null && `[${citation.number}] `}{citation.filename}{citation.page_number != null && ` · Page ${citation.page_number}`}</p>
            {citation.snippet && <blockquote className="ws-quote">{citation.snippet}</blockquote>}
          </div>
        </li>)}</ol>
      </details>}
    </article>)}
    {item?.kind === 'session' && !item.messages.length && <Empty>This conversation has no messages yet.</Empty>}
  </main>
}
