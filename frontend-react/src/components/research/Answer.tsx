import { useState } from 'react'
import { BookOpen, Check, Copy } from 'lucide-react'
import { Link } from 'react-router-dom'
import { submitFeedback } from '../../api/ask'
import type { Authorization } from '../../api/client'
import { useAction } from '../../hooks/useAction'
import type { AgentStep, ChatMessage, Citation, Confidence } from '../../types/chat'
import { sourceHref } from '../../utils/source'
import { Problem } from '../workspace/Workspace'
import { SharePanel } from '../workspace/SharePanel'
import { AnswerMarkdown } from './AnswerMarkdown'

const reasons: Record<string, string> = {
  model_error: 'The model returned an error',
  no_sources: 'No matching sources',
  not_found: 'The answer was unavailable in the sources',
  strong_match: 'Strong retrieval match',
  moderate_match: 'Moderate retrieval match',
  weak_match: 'Weak retrieval match',
  read_sections: 'The agent read sections directly',
  demo_mode: 'Demo model',
  well_cited: 'Most claims have citations',
  partly_cited: 'Some claims have citations',
  few_citations: 'Few claims have citations',
  partial_answer: 'Some requested findings could not be verified',
  invented_citations: 'The answer referenced unknown citation numbers',
  single_source: 'One cited document',
  multiple_sources: 'Multiple cited documents',
}

export function ConfidenceBadge({ confidence }: { confidence: Confidence }) {
  return <details className="ws-details">
    <summary>{confidence.level[0].toUpperCase() + confidence.level.slice(1)} confidence{typeof confidence.score === 'number' && ` · ${Math.round(confidence.score * 100)}%`}</summary>
    {typeof confidence.coverage === 'number' && <p className="workspace-muted mt-2 text-sm">Citation coverage {Math.round(confidence.coverage * 100)}% · Retrieval strength {Math.round(confidence.retrieval * 100)}%</p>}
    {Array.isArray(confidence.reasons) && <ul className="workspace-muted mt-1 list-disc pl-4 text-sm">
      {confidence.reasons.map((reason, index) => <li key={index}>{reasons[reason.code] ?? reason.code.replaceAll('_', ' ')}</li>)}
    </ul>}
  </details>
}

export function Sources({ citations }: { citations: Citation[] }) {
  if (!citations.length) return null
  return <details className="ws-details">
    <summary>Sources ({citations.length})</summary>
    <ul className="mt-2">{citations.map((citation) => <li className="ws-row" key={`${citation.number}:${citation.chunk_id}`}>
      <div><Link to={sourceHref(citation.document_id, citation.chunk_id, citation.page_number)}>
        [{citation.number}] {citation.filename}{citation.page_number != null && ` · Page ${citation.page_number}`}
      </Link>{citation.snippet && <blockquote className="ws-quote">{citation.snippet}</blockquote>}</div>
    </li>)}</ul>
  </details>
}

export function AgentActivity({ steps }: { steps: AgentStep[] }) {
  if (!steps.length) return null
  return <details className="ws-details">
    <summary>Agent activity ({steps.length})</summary>
    <ol>{steps.map((step, index) => <li className="ws-row" key={index}>
      <div><p className="font-medium">{step.tool.replaceAll('_', ' ')}</p><p className="workspace-muted">{step.summary}</p>
        {Object.keys(step.args || {}).length > 0 && <pre className="ws-copy workspace-muted mt-1 text-xs">{JSON.stringify(step.args, null, 2)}</pre>}
      </div>
    </li>)}</ol>
  </details>
}

export function AnswerHeading({ message }: { message?: ChatMessage }) {
  const metadata = message && [message.mode === 'agent' ? 'Agent' : message.mode === 'rag' ? 'RAG' : null, message.model,
    message.tokens_used != null && `${message.tokens_used} tokens`, message.latency != null && `${message.latency.toFixed(2)} s`]
    .filter(Boolean).join(' · ')

  return <div className="ask-answer-heading">
    <span className="ask-brand ask-answer-mark"><BookOpen size={17} aria-hidden /></span>
    <div><h3>Assistant</h3>{metadata && <p className="ask-answer-meta">{metadata}</p>}</div>
  </div>
}

export function Answer({ auth, message }: { auth: Authorization; message: ChatMessage }) {
  const [rating, setRating] = useState('1')
  const [recorded, setRecorded] = useState(false)
  const [copied, setCopied] = useState(false)
  const action = useAction()
  const clipboard = useAction()

  return <article className="ask-answer" aria-label="Assistant answer">
    <AnswerHeading message={message} />
    <AgentActivity steps={message.steps} />
    <AnswerMarkdown content={message.content} citations={message.citations} />
    <Sources citations={message.citations} />
    {message.confidence && <ConfidenceBadge confidence={message.confidence} />}
    <Problem>{clipboard.error}</Problem>
    <div className="workspace-actions ask-answer-actions">
      <button className="ask-icon" type="button" aria-label={copied ? 'Answer copied' : 'Copy answer'}
        title={copied ? 'Answer copied' : 'Copy answer'} disabled={clipboard.busy} onClick={() => void clipboard.run(async () => {
          await navigator.clipboard.writeText(message.content)
          setCopied(true)
        })}>
        {copied ? <Check size={17} aria-hidden /> : <Copy size={17} aria-hidden />}
      </button>
      <SharePanel auth={auth} kind="message" id={message.id} label="Share answer" />
      <details className="ws-details">
        <summary>Rate answer</summary>
        <form className="workspace-stack mt-3" onSubmit={(event) => {
          event.preventDefault()
          const comment = String(new FormData(event.currentTarget).get('comment')).trim()
          void action.run(async () => {
            setRecorded(false)
            await submitFeedback(auth, message.id, Number(rating), comment)
            setRecorded(true)
          })
        }}>
          <label className="ws-field">Rating<select value={rating} onChange={(event) => setRating(event.target.value)}>
            <option value="1">Helpful</option><option value="-1">Unhelpful</option><option value="0">Neutral</option>
          </select></label>
          <label className="ws-field">Comment (optional)<textarea name="comment" maxLength={1000} rows={2} /></label>
          <button className="ws-button" disabled={action.busy}>Send feedback</button>
          <Problem>{action.error}</Problem>
          {recorded && <p role="status">Feedback recorded.</p>}
        </form>
      </details>
    </div>
  </article>
}
