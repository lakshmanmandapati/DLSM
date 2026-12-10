import { AlertCircle, Check, ChevronRight, Clock3, Loader2, Search, SlidersHorizontal, Square } from 'lucide-react'
import { useEffect, useState, type FormEvent } from 'react'
import { listDocuments } from '../api/documents'
import { ResearchAnswer } from '../components/research/ResearchAnswer'
import { useAuth } from '../context/useAuth'
import { isResearchActive, useResearch } from '../hooks/useResearch'
import type { DocumentSummary } from '../types/document'
import type { ResearchEvent, ResearchRequest, RunState } from '../types/research'

const maxQuestionLength = 500
const selectionLimit = 32
const panel = 'rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6'
const primary = 'inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-3.5 py-2 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50'
const secondary = 'inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50'

const stateLabels: Record<RunState, string> = {
  queued: 'Queued',
  running: 'Researching',
  awaiting_continuation: 'More research available',
  completed: 'Research finished',
  failed: 'Research failed',
  cancelling: 'Cancellation requested',
  cancelled: 'Cancelled',
  interrupted: 'Research interrupted',
  expired: 'Run expired',
}

const errors: Record<string, string> = {
  unauthorized: 'The selected documents, versions, or account session are unavailable. Check your selection or sign in again.',
  scope_changed: 'The research scope changed. Ask the question again to use current sources.',
  source_changed: 'A source changed during research. Ask the question again to use current evidence.',
  invalid_continuation: 'The continuation expired or became unavailable. Ask the question again to restart.',
  storage: 'The document store could not complete the request. Try again shortly.',
  provider_timeout: 'The model service timed out. Try again shortly.',
  provider_rate_limit: 'The model service is rate limited. Try again shortly.',
  provider_deferred: 'The model request is waiting for capacity. Try again shortly.',
  provider_cooldown: 'The model service is cooling down after a rate limit. Retry shortly.',
  provider_budget: 'The request exceeds the configured model budget. Narrow the document scope.',
  provider_configuration: 'The model service budget is not configured. Contact the service administrator.',
  provider_unavailable: 'The model service is unavailable. Try again shortly.',
  invalid_provider_response: 'The model service returned an invalid response. Try again.',
  invalid_result: 'The service could not verify the research result. Ask the question again.',
  answer_budget: 'The service reached an answer processing or retention limit. Narrow the question or choose fewer documents.',
}

function activityText(event: ResearchEvent): string | undefined {
  const count = event.count ?? 0
  const messages: Record<string, string> = {
    research_queued: 'Research queued',
    research_started: 'Research started',
    research_restarted: 'Research resumed from its saved progress after a service restart',
    question_understood: 'Question and requested information identified',
    scope_resolved: `Authorized scope resolved across ${count} documents`,
    discovery_completed: `Contextual discovery found ${count} ranked sources`,
    source_examined: `Document examined across ${count} pages`,
    batch_extracted: `${count} records extracted from a source`,
    calculations_completed: `${count} calculations evaluated`,
    budget_reached: 'A research batch reached its processing limit',
    continued: 'Loaded research progress',
    provider_deferred: 'Model request deferred until capacity is available',
    evidence_validation_started: 'Evidence validation started',
    evidence_validation_completed: `${count} evidence spans validated`,
    citations_validated: `${count} citations confirmed`,
    answer_prepared: 'Answer prepared',
    additional_research_required: 'Additional research needed',
    research_completed: 'Research finished',
    research_failed: 'Research failed',
    research_interrupted: 'Research interrupted',
    cancellation_requested: 'Cancellation requested',
    research_cancelled: 'Research cancelled',
    page_queued: 'Result page queued',
    page_started: 'Preparing the next result page',
    retention_limit_reached: 'Result retention limit reached',
  }
  return messages[event.kind]
}

function Activity({ events, truncated }: { events: ResearchEvent[]; truncated: boolean }) {
  const [expanded, setExpanded] = useState(false)
  const entries = events.flatMap((event) => {
    const label = activityText(event)
    return label ? [{ event, label }] : []
  })
  const visible = expanded ? entries : entries.slice(-7)
  return (
    <section className={panel} aria-labelledby="research-activity">
      <h2 id="research-activity" className="text-base font-semibold text-slate-900">Research activity</h2>
      {truncated && <p className="mt-1 text-xs text-slate-600">Earlier events have expired from the activity history.</p>}
      <ol className="mt-3 space-y-0.5" aria-live="polite" aria-relevant="additions">
        {visible.map(({ event, label }) => {
          const failed = ['research_failed', 'research_interrupted', 'retention_limit_reached'].includes(event.kind)
          const Icon = failed ? AlertCircle : event.kind.endsWith('_queued') ? Clock3 : Check
          return (
            <li key={event.sequence} className="flex gap-2.5 border-b border-slate-100 py-2 text-sm last:border-0">
              <Icon size={15} className={`mt-0.5 shrink-0 ${failed ? 'text-red-700' : 'text-indigo-600'}`} aria-hidden />
              <span className="grow text-slate-700">{label}</span>
              <time dateTime={event.at} className="shrink-0 text-xs tabular-nums text-slate-500">
                {new Date(event.at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}
              </time>
            </li>
          )
        })}
      </ol>
      {!entries.length && <p className="mt-2 text-sm text-slate-600">Waiting for activity from the research service.</p>}
      {entries.length > 7 && (
        <button type="button" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}
          className="mt-3 text-sm font-semibold text-indigo-700 hover:underline">
          {expanded ? 'Show recent activity' : 'Show all available activity'}
        </button>
      )}
    </section>
  )
}

function ScopeSelector({ token, selected, setSelected, excludeArchived, setExcludeArchived, disabled }: {
  token: string
  selected: number[]
  setSelected: (selected: number[]) => void
  excludeArchived: boolean
  setExcludeArchived: (value: boolean) => void
  disabled: boolean
}) {
  const [open, setOpen] = useState(false)
  const [documents, setDocuments] = useState<DocumentSummary[] | null>(null)
  const [problem, setProblem] = useState(false)
  const [retry, setRetry] = useState(0)

  useEffect(() => {
    if (!open || documents !== null) return
    const controller = new AbortController()
    listDocuments(token, { limit: 100, signal: controller.signal })
      .then((items) => { if (!controller.signal.aborted) setDocuments(items) })
      .catch(() => { if (!controller.signal.aborted) setProblem(true) })
    return () => controller.abort()
  }, [documents, open, retry, token])

  return (
    <details className="mt-4 rounded-lg border border-slate-200" onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary className="flex cursor-pointer items-center justify-between gap-2 px-3 py-2.5 text-sm font-medium text-slate-700">
        <span className="flex items-center gap-2"><SlidersHorizontal size={15} aria-hidden /> Research scope</span>
        <span className="text-xs text-slate-600">{selected.length ? `${selected.length} selected` : excludeArchived ? 'Library excluding archives' : 'Entire library'}</span>
      </summary>
      <fieldset disabled={disabled} className="border-t border-slate-100 px-3 py-3">
        <legend className="sr-only">Research scope options</legend>
        <label className="flex items-center gap-2 text-sm text-slate-800">
          <input type="checkbox" checked={excludeArchived} onChange={(event) => setExcludeArchived(event.target.checked)} />
          Exclude archived documents
        </label>
        <p className="mt-3 text-xs text-slate-600">Choose up to {selectionLimit} documents below, or leave all unchecked to search the library.</p>
        {!documents && !problem && <p className="mt-2 text-sm text-slate-600">Loading documents…</p>}
        {problem && (
          <button type="button" onClick={() => { setProblem(false); setRetry((value) => value + 1) }} className="mt-2 text-sm font-medium text-indigo-700 hover:underline">
            Retry loading documents
          </button>
        )}
        {documents?.length === 0 && <p className="mt-2 text-sm text-slate-600">Your library is empty.</p>}
        {documents && documents.length > 0 && (
          <div className="mt-2 max-h-44 space-y-1 overflow-y-auto rounded border border-slate-200 p-2">
            {documents.map((document) => {
              const checked = selected.includes(document.id)
              return (
                <label key={document.id} className="flex items-start gap-2 p-1 text-sm text-slate-800">
                  <input type="checkbox" className="mt-1" checked={checked} disabled={!checked && selected.length >= selectionLimit}
                    onChange={() => setSelected(checked ? selected.filter((id) => id !== document.id) : [...selected, document.id])} />
                  <span className="min-w-0 break-words">{document.name} <span className="text-xs text-slate-500">{document.file_type}</span></span>
                </label>
              )
            })}
          </div>
        )}
        {documents?.length === 100 && <p className="mt-2 text-xs text-slate-600">The scope picker shows the 100 most recent documents.</p>}
      </fieldset>
    </details>
  )
}

function ResearchWorkspace({ token, userId }: { token: string; userId: number }) {
  const research = useResearch(token, userId)
  const { run, result } = research
  const [question, setQuestion] = useState<string | null>(null)
  const [selected, setSelected] = useState<number[]>([])
  const [excludeArchived, setExcludeArchived] = useState(false)
  const [validation, setValidation] = useState<string | null>(null)
  const input = question ?? research.pendingRequest?.question ?? run?.question ?? ''
  const active = isResearchActive(run)
  const restoring = Boolean(research.runId && !run && !research.pollFailed)
  const blockSubmit = active || research.busy || restoring
  const hasContinuation = run?.continuation === 'research'
  const canCancel = (active && run?.state !== 'cancelling') || hasContinuation

  function ask(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (blockSubmit) return
    const submitted = input.trim()
    if (!submitted) {
      setValidation('Enter a question to start research.')
      return
    }
    if (submitted.length > maxQuestionLength) {
      setValidation('Use 500 characters or fewer.')
      return
    }
    setValidation(null)
    const request: ResearchRequest = { question: submitted }
    if (selected.length) request.document_ids = selected
    if (excludeArchived) request.restrictions = { exclude_archived: true }
    void research.submit(request)
  }

  return (
    <div className="min-w-0 space-y-5">
      <header>
        <h1 className="text-2xl font-semibold tracking-tight text-slate-900">Document Intelligence</h1>
        <p className="mt-1 text-sm text-slate-600">Research your documents and follow each answer back to its sources.</p>
      </header>

      <section className={panel} aria-label="Ask a research question">
        <form onSubmit={ask}>
          <label htmlFor="research-question" className="block text-sm font-medium text-slate-900">Your question</label>
          <textarea id="research-question" rows={3} maxLength={maxQuestionLength} value={input}
            onChange={(event) => { setQuestion(event.target.value); setValidation(null) }}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
                event.preventDefault()
                event.currentTarget.form?.requestSubmit()
              }
            }}
            aria-invalid={Boolean(validation)} aria-describedby="research-question-count"
            placeholder="What does the library say about the project's milestones?"
            className="mt-2 w-full resize-y rounded-lg border border-slate-300 px-3 py-2.5 text-sm leading-relaxed text-slate-900 placeholder:text-slate-500 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none" />
          <p id="research-question-count" className="mt-1 text-right text-xs tabular-nums text-slate-600">{input.length}/{maxQuestionLength}</p>
          {validation && <p role="alert" className="mt-2 text-sm text-red-700">{validation}</p>}
          <ScopeSelector token={token} selected={selected} setSelected={setSelected}
            excludeArchived={excludeArchived} setExcludeArchived={setExcludeArchived} disabled={research.busy} />
          <div className="mt-4 flex items-center gap-3">
            <button type="submit" disabled={blockSubmit} className={primary}>
              {research.busy && !run ? <Loader2 size={16} className="animate-spin" aria-hidden /> : <Search size={16} aria-hidden />}
              {research.busy && !run ? 'Submitting…' : 'Start research'}
            </button>
            {restoring && <span role="status" className="text-sm text-slate-600">Restoring research…</span>}
          </div>
        </form>
      </section>

      {research.problem && (
        <div role="alert" className="flex flex-wrap items-center gap-2 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800">
          <AlertCircle size={16} aria-hidden />
          <p className="grow">{research.problem}</p>
          {(research.pollFailed || research.runId || research.pendingRequest) && (
            <button type="button" onClick={research.retry} disabled={research.busy}
              className="font-semibold underline underline-offset-2">Retry connection</button>
          )}
        </div>
      )}

      {run && (
        <>
          <section className={panel} aria-label="Research execution">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="min-w-0">
                <p role="status" className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                  {active && <Loader2 size={16} className="animate-spin text-indigo-600" aria-hidden />}
                  {run.state === 'awaiting_continuation' && ['provider_deferred', 'provider_cooldown', 'provider_rate_limit'].includes(run.error?.code ?? '')
                    ? 'Waiting for model capacity' : stateLabels[run.state]}
                </p>
                <p className="mt-1 break-words text-sm text-slate-700">{run.question}</p>
                {run.state === 'cancelling' && <p className="mt-2 text-xs text-slate-600">Waiting for the current operation to stop.</p>}
              </div>
              <div className="flex flex-wrap gap-2">
                {hasContinuation && !['provider_deferred', 'provider_cooldown', 'provider_rate_limit'].includes(run.error?.code ?? '') && (
                  <button type="button" className={primary} disabled={research.busy} onClick={() => void research.act('continue')}>
                    Continue research
                    <ChevronRight size={16} aria-hidden />
                  </button>
                )}
                {canCancel && (
                  <button type="button" className={secondary} disabled={research.busy} onClick={() => void research.act('cancel')}>
                    <Square size={13} aria-hidden /> Cancel research
                  </button>
                )}
              </div>
            </div>
            {run.state === 'awaiting_continuation' && ['provider_deferred', 'provider_cooldown', 'provider_rate_limit'].includes(run.error?.code ?? '') && (
              <p className="mt-3 text-sm text-slate-600">
                Research will resume automatically when model capacity is available. You can cancel this run while it waits.
              </p>
            )}
            {run.error && <p role="alert" className="mt-3 text-sm text-red-800">
              {errors[run.error.code] ?? 'The research service encountered a technical problem. Try the question again.'}
            </p>}
          </section>
          {research.resultLoading && <p role="status" className="text-sm text-slate-600">Loading validated results…</p>}
          {result && <ResearchAnswer answer={result} run={run} busy={research.busy || research.resultLoading || active}
            selectPage={research.selectPage} nextPage={() => void research.act('next-page')} />}
          <Activity key={run.run_id} events={research.events} truncated={research.truncated} />
        </>
      )}
    </div>
  )
}

export function DocumentIntelligencePage() {
  const { accessToken, user } = useAuth()
  return accessToken && user ? <ResearchWorkspace key={user.id} token={accessToken} userId={user.id} /> : null
}
