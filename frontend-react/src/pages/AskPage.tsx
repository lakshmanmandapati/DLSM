import { lazy, Suspense, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactNode } from 'react'
import { ArrowDown, ArrowUp, BookOpen, Check, ChevronDown, Download, Ellipsis, Folder, PanelLeft, PanelRight, Paperclip, Plus, Search, Square, X } from 'lucide-react'
import { Link, useOutletContext, useSearchParams } from 'react-router-dom'
import * as chat from '../api/ask'
import { ApiError, downloadFile, errorMessage, type Authorization } from '../api/client'
import { getDocument, listDocuments } from '../api/documents'
import { DocumentSelection } from '../components/documents/DocumentSelection'
import type { WorkspaceContext } from '../components/layout/AppShell'
import { AgentActivity, Answer, AnswerHeading, Sources } from '../components/research/Answer'
import { AnswerMarkdown } from '../components/research/AnswerMarkdown'
import { SharePanel } from '../components/workspace/SharePanel'
import { Loading, Problem } from '../components/workspace/Workspace'
import { useAuth } from '../context/useAuth'
import { useAction } from '../hooks/useAction'
import { useResource } from '../hooks/useResource'
import type { AgentStep, ChatMode, ChatSession, Citation } from '../types/chat'
import type { Repository } from '../types/document'
import { formatDateTime } from '../utils/documentFormat'
import { groupCitedPdfPages, referencedPageCitations } from '../utils/citedPdfPages'
import './AskPage.css'

const narrowAskLayout = '(max-width: 899px)'
const CitedPdfCanvas = lazy(() => import('../components/research/CitedPdfCanvas').then((module) => ({ default: module.CitedPdfCanvas })))

function subscribeToAskLayout(onChange: () => void) {
  const query = window.matchMedia(narrowAskLayout)
  query.addEventListener('change', onChange)
  return () => query.removeEventListener('change', onChange)
}

function isNarrowAskLayout() {
  return window.matchMedia(narrowAskLayout).matches
}

export function AskPage() {
  const { authorization } = useAuth()
  const { repositories, repository } = useOutletContext<WorkspaceContext>()

  return <div className="workspace ask-workspace">
    <h1 className="sr-only">Ask your documents</h1>
    {authorization && repository && repositories.data
      ? <Conversations key={repository.id} auth={authorization} repository={repository.id} repositories={repositories.data} />
      : <div className="ask-empty">
        <Problem retry={repositories.reload}>{repositories.error}</Problem>
        {repositories.loading && <Loading>Loading repositories…</Loading>}
        {repositories.data?.length === 0 && <>
          <span className="ask-brand ask-empty-mark"><BookOpen size={26} aria-hidden /></span>
          <h2>Ask your documents</h2>
          <p><Link to="/">Create a repository</Link> to start a conversation.</p>
        </>}
      </div>}
  </div>
}

function Conversations({ auth, repository, repositories }: {
  auth: Authorization; repository: string; repositories: Repository[]
}) {
  const [params, setParams] = useSearchParams()
  const [creating, setCreating] = useState(false)
  const [filter, setFilter] = useState('')
  const [sidebar, setSidebar] = useState<boolean>()
  const [settings, setSettings] = useState<{ id: string; open: boolean }>()
  const [answering, setAnswering] = useState<string>()
  const historySearch = useRef<HTMLInputElement>(null)
  const narrow = useSyncExternalStore(subscribeToAskLayout, isNarrowAskLayout)
  const sidebarOpen = sidebar ?? false
  const sidebarLabel = sidebarOpen ? 'Hide conversations' : 'Show conversations'
  const sessions = useResource(repository, (signal) => chat.listSessions(auth, repository, signal))
  const action = useAction()
  const requested = params.get('session')
  const session = requested ? sessions.data?.find((item) => item.id === requested) : sessions.data?.[0]
  const settingsSession = sessions.data?.find((item) => item.id === settings?.id)
  const visible = sessions.data?.filter((item) => item.title.toLowerCase().includes(filter.trim().toLowerCase()))

  function select(id?: string) {
    setParams(id ? { repository, session: id } : { repository })
  }

  function closeOnMobile() {
    if (narrow) setSidebar(false)
  }

  const sidebarToggle = <button className="ask-icon ask-sidebar-toggle" type="button" aria-label={sidebarLabel}
    title={sidebarLabel} aria-expanded={sidebarOpen} aria-controls="ask-history" onClick={() => setSidebar(!sidebarOpen)}>
    <PanelLeft size={18} aria-hidden />
  </button>

  return <div className="ask-layout" data-sidebar={sidebarOpen ? 'open' : 'closed'}>
    <button className="ask-scrim" type="button" aria-label="Dismiss conversations" onClick={() => setSidebar(false)} />
    <aside className="ask-history" id="ask-history" aria-label="Conversations">
      <div className="ask-history-header">
        <button className="ask-icon" type="button" aria-label="Hide conversations" title="Hide conversations"
          aria-expanded="true" aria-controls="ask-history" onClick={() => setSidebar(false)}><PanelLeft size={19} aria-hidden /></button>
        <h2>Conversations</h2>
        <button className="ask-icon ask-new" type="button" aria-label="New conversation" title="New conversation"
          aria-expanded={creating} aria-controls="ask-create-conversation" onClick={() => setCreating(!creating)}>
          <Plus size={19} aria-hidden />
        </button>
      </div>
      <label className="ask-history-search">
        <Search size={16} aria-hidden />
        <input ref={historySearch} type="search" aria-label="Search conversations" placeholder="Search chats…" value={filter}
          onChange={(event) => setFilter(event.target.value)} />
      </label>
      <form className="ask-create workspace-stack" id="ask-create-conversation" hidden={!creating} onSubmit={(event) => {
        event.preventDefault()
        const title = String(new FormData(event.currentTarget).get('title')).trim()
        void action.run(async () => {
          const created = await chat.createSession(auth, repository, title || undefined)
          sessions.replace([created, ...(sessions.data ?? [])])
          sessions.reload()
          setCreating(false)
          setFilter('')
          select(created.id)
          closeOnMobile()
        })
      }}>
        <label className="ws-field">Title (optional)<input name="title" maxLength={255} /></label>
        <button className="ws-button ws-primary" disabled={action.busy}>Start conversation</button>
      </form>
      <div className="ask-history-list">
        <Problem>{action.error}</Problem>
        {sessions.data && <Problem retry={sessions.reload}>{sessions.error}</Problem>}
        {sessions.data?.length === 0 && <p className="ask-history-note">No saved conversations.</p>}
        {!!sessions.data?.length && visible?.length === 0 && <p className="ask-history-note">No matching conversations.</p>}
        <ul>
          {visible?.map((item) => <li className="ask-history-row" key={item.id}>
            <Link to={`/ask?repository=${repository}&session=${item.id}`} aria-current={item.id === session?.id ? 'true' : undefined}
              className="ask-history-link" title={item.title} onClick={closeOnMobile}>{item.title}</Link>
            <button className="ask-icon" type="button" aria-label={`Conversation settings for ${item.title}`}
              aria-haspopup="dialog" title="Conversation settings" onClick={(event) => {
                event.currentTarget.focus()
                setSettings({ id: item.id, open: true })
              }}><Ellipsis size={18} aria-hidden /></button>
          </li>)}
        </ul>
      </div>
      <div className="ask-history-repository">
        <AskRepositoryPicker repositories={repositories} value={repository} disabled={action.busy}
          onChange={(id) => setParams({ repository: id })} />
      </div>
    </aside>
    <div className="ask-stage">
      {session ? <Conversation key={session.id} auth={auth} session={session} sidebarToggle={sidebarToggle} onUpdated={sessions.reload}
        onAnsweringChange={(id, busy) => setAnswering((current) => busy ? id : current === id ? undefined : current)} /> : <div className="ask-empty">
        {!sidebarOpen && <div className="ask-empty-sidebar-toggle">{sidebarToggle}</div>}
        {(sessions.loading || sessions.error) && <div className="ask-stage-status">
          {sessions.loading && <Loading>Loading conversations…</Loading>}
          <Problem retry={sessions.reload}>{sessions.error}</Problem>
        </div>}
        {sessions.data && <>
          <span className="ask-brand ask-empty-mark"><BookOpen size={26} aria-hidden /></span>
          <h2>{requested ? 'Conversation unavailable' : 'Ask your documents'}</h2>
          <p>{requested ? 'Choose another conversation or start a new one.' : 'Start a conversation to ask your first question.'}</p>
          <button className="ws-button ws-primary" type="button" onClick={() => { setSidebar(true); setCreating(true) }}>
            <Plus size={16} aria-hidden /> Start a conversation
          </button>
        </>}
      </div>}
    </div>
    {settings && settingsSession && <ConversationSettings key={settingsSession.id} auth={auth} session={settingsSession}
      open={settings.open} answering={answering === settingsSession.id}
      onClose={() => setSettings({ id: settingsSession.id, open: false })}
      onRenamed={() => {
        if (!requested && session && session.id !== settingsSession.id) select(session.id)
        sessions.reload()
      }} onDeleted={() => {
        setSettings(undefined)
        sessions.replace((sessions.data ?? []).filter((item) => item.id !== settingsSession.id))
        if (session?.id === settingsSession.id) select()
        sessions.reload()
        historySearch.current?.focus()
      }} />}
  </div>
}

function AskRepositoryPicker({ repositories, value, disabled, onChange }: {
  repositories: Repository[]; value: string; disabled: boolean; onChange: (id: string) => void
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const search = useRef<HTMLInputElement>(null)
  const heading = useId()
  const [filter, setFilter] = useState('')
  const selected = repositories.find((item) => item.id === value)
  const query = filter.trim().toLowerCase()
  const visible = repositories.filter((item) => item.name.toLowerCase().includes(query))

  return <>
    <span className="ask-repository-label">Repository</span>
    <button type="button" className="ws-button ask-repository-trigger" aria-haspopup="dialog"
      aria-label={`Repository: ${selected?.name ?? 'Select repository'}`} disabled={disabled} onClick={(event) => {
        event.currentTarget.focus()
        setFilter('')
        dialog.current?.showModal()
        search.current?.focus()
      }}>
      <span className="truncate">{selected?.name ?? 'Select repository'}</span>
      <ChevronDown size={16} className="shrink-0" aria-hidden />
    </button>
    <dialog ref={dialog} className="workspace-panel workspace-dialog" aria-labelledby={heading}>
      <div className="workspace-stack">
        <header className="workspace-dialog-header items-center">
          <h2 id={heading}>Select repository</h2>
          <button type="button" className="ask-icon" aria-label="Close repository picker" onClick={() => dialog.current?.close()}>
            <X size={18} aria-hidden />
          </button>
        </header>
        <label className="ask-history-search">
          <Search size={16} aria-hidden />
          <input ref={search} type="search" aria-label="Search repositories" placeholder="Search repositories…"
            value={filter} onChange={(event) => setFilter(event.target.value)} />
        </label>
        {visible.length === 0 ? <p className="workspace-muted text-sm" role="status">No matching repositories.</p> :
          <ul className="ask-repository-results" aria-label="Repositories">
            {visible.map((item) => <li key={item.id}>
              <button type="button" className="ask-repository-option" aria-current={item.id === value ? 'true' : undefined}
                onClick={() => {
                  dialog.current?.close()
                  if (item.id !== value) onChange(item.id)
                }}>
                <Folder size={16} className="shrink-0" aria-hidden />
                <span>{item.name}</span>
                {item.id === value && <Check size={16} className="shrink-0" aria-hidden />}
              </button>
            </li>)}
          </ul>}
      </div>
    </dialog>
  </>
}

function ConversationSettings({ auth, session, open, answering, onClose, onRenamed, onDeleted }: {
  auth: Authorization; session: ChatSession; open: boolean; answering: boolean
  onClose: () => void; onRenamed: () => void; onDeleted: () => void
}) {
  const { id, title } = session
  const dialog = useRef<HTMLDialogElement>(null)
  const heading = useId()
  const action = useAction()
  const [confirmDelete, setConfirmDelete] = useState(false)

  useLayoutEffect(() => {
    const popup = dialog.current
    if (open && popup && !popup.open) popup.showModal()
    if (!open && popup?.open) popup.close()
  }, [open])

  return <dialog ref={dialog} className="workspace-panel workspace-dialog" aria-labelledby={heading}
    onCancel={(event) => { event.preventDefault(); if (!action.busy) { setConfirmDelete(false); onClose() } }}>
    <div className="workspace-stack">
      <header className="workspace-dialog-header">
        <div className="min-w-0">
          <h2 id={heading}>Conversation settings</h2>
          <p className="workspace-muted break-all text-sm">{title}</p>
        </div>
        <button className="ask-icon" type="button" aria-label="Close conversation settings" title="Close conversation settings"
          disabled={action.busy} onClick={() => { setConfirmDelete(false); onClose() }}><X size={18} aria-hidden /></button>
      </header>
      <form className="workspace-stack" onSubmit={(event) => {
        event.preventDefault()
        const value = String(new FormData(event.currentTarget).get('title')).trim()
        if (value && !answering) void action.run(async () => { await chat.renameSession(auth, id, value); onRenamed() })
      }}>
        <label className="ws-field">Conversation title<input key={title} name="title" defaultValue={title} maxLength={255} required disabled={action.busy || answering} /></label>
        <button className="ws-button" disabled={action.busy || answering}>Rename conversation</button>
      </form>
      <button className="ws-button" type="button" disabled={action.busy} onClick={() => void action.run(async () =>
        downloadFile(await chat.exportSession(auth, id), `${title.replace(/[\\/:"*?<>|]/g, '_')}.md`))}>
        <Download size={15} aria-hidden /> Export Markdown
      </button>
      <SharePanel auth={auth} kind="session" id={id} label="Share conversation" />
      {confirmDelete ? <div className="workspace-stack" role="group" aria-labelledby={`${heading}-delete`}>
        <h3 id={`${heading}-delete`}>Delete this conversation?</h3>
        <p className="workspace-muted text-sm">“{title}” and all its messages will be permanently deleted.</p>
        <div className="workspace-actions justify-end">
          <button className="ws-button" type="button" disabled={action.busy} onClick={() => setConfirmDelete(false)}>Cancel</button>
          <button className="ws-button ws-danger" type="button" disabled={action.busy || answering} onClick={() => void action.run(async () => {
            await chat.deleteSession(auth, id)
            dialog.current?.close()
            onDeleted()
          })}>Delete conversation</button>
        </div>
      </div> : <button className="ws-button ws-danger" type="button" disabled={action.busy || answering}
        onClick={() => setConfirmDelete(true)}>Delete conversation</button>}
      <Problem>{action.error}</Problem>
    </div>
  </dialog>
}

interface Draft {
  question: string
  content: string
  steps: AgentStep[]
  citations: Citation[]
  query?: string
}

function UserMessage({ content, timestamp }: { content: string; timestamp?: string }) {
  return <article className="ask-user-message" aria-label="Your question" title={timestamp ? formatDateTime(timestamp) : undefined}>
    <p className="ws-copy">{content}</p>
  </article>
}

function Conversation({ auth, session, sidebarToggle, onUpdated, onAnsweringChange }: {
  auth: Authorization; session: ChatSession; sidebarToggle: ReactNode; onUpdated: () => void
  onAnsweringChange: (id: string, busy: boolean) => void
}) {
  const { id, documents_repository_id: repository } = session
  const transcript = useResource(id, (signal) => chat.listMessages(auth, id, signal))
  const [question, setQuestion] = useState('')
  const [mode, setMode] = useState<ChatMode>('agent')
  const [topK, setTopK] = useState('')
  const [selected, setSelected] = useState<string[]>([])
  const [stream, setStream] = useState(true)
  const [showOptions, setShowOptions] = useState(false)
  const [draft, setDraft] = useState<Draft | null>(null)
  const [notice, setNotice] = useState('')
  const [sendError, setSendError] = useState('')
  const [rewrittenQuery, setRewrittenQuery] = useState('')
  const [awayFromLatest, setAwayFromLatest] = useState(false)
  const [canvasPreference, setCanvasPreference] = useState<{ answerId: string; open: boolean }>()
  const canvasToggle = useRef<HTMLButtonElement>(null)
  const narrow = useSyncExternalStore(subscribeToAskLayout, isNarrowAskLayout)
  const request = useRef<AbortController | null>(null)
  const scrollbox = useRef<HTMLDivElement>(null)
  const shouldFollow = useRef(true)
  const options = useRef<HTMLDetailsElement>(null)
  const latestAnswer = draft ? undefined : transcript.data?.findLast((message) => message.role === 'assistant')
  const pageCitations = useMemo(() => referencedPageCitations(latestAnswer), [latestAnswer])
  const documents = useResource(showOptions ? repository : null, (signal) => listDocuments(auth, repository, signal),
    (items) => items.some((document) => ['pending', 'processing'].includes(document.status)))
  const citedDocuments = useResource(pageCitations.length > 0 && latestAnswer ? latestAnswer.id : null, async (signal) => {
    const ids = [...new Set(pageCitations.map((citation) => citation.document_id))]
    const results = await Promise.allSettled(ids.map((documentId) => getDocument(auth, documentId, signal)))
    return {
      documents: results.flatMap((result) => result.status === 'fulfilled' ? [result.value] : []),
      failed: results.some((result) => result.status === 'rejected' &&
        !(result.reason instanceof ApiError && result.reason.status === 404)),
    }
  })
  const pdfGroups = useMemo(() => groupCitedPdfPages(pageCitations, citedDocuments.data?.documents), [pageCitations, citedDocuments.data])
  const canvasOpen = Boolean(latestAnswer && pdfGroups.length > 0 &&
    (canvasPreference?.answerId === latestAnswer.id ? canvasPreference.open : !narrow))

  function closeCanvas() {
    if (latestAnswer) setCanvasPreference({ answerId: latestAnswer.id, open: false })
    canvasToggle.current?.focus()
  }

  useEffect(() => () => request.current?.abort(), [])
  useEffect(() => {
    if (shouldFollow.current && scrollbox.current) scrollbox.current.scrollTop = scrollbox.current.scrollHeight
  }, [draft, transcript.data, canvasOpen])

  async function send() {
    const message = question.trim()
    if (!message || request.current || !transcript.data) return
    const controller = new AbortController()
    request.current = controller
    onAnsweringChange(id, true)
    if (options.current) options.current.open = false
    setSendError('')
    setNotice('')
    setRewrittenQuery('')
    setDraft({ question: message, content: '', citations: [], steps: [] })
    shouldFollow.current = true
    const body = { message, mode, top_k: topK ? Number(topK) : undefined, document_ids: selected.length ? selected : undefined }
    try {
      const response = stream ? await chat.streamAnswer(auth, id, body, controller.signal, {
        token: ({ text }) => setDraft((previous) => previous && { ...previous, content: previous.content + text }),
        reset: () => setDraft((previous) => previous && { ...previous, content: '' }),
        citations: ({ citations }) => setDraft((previous) => previous && { ...previous, citations }),
        step: (step) => setDraft((previous) => previous && { ...previous, steps: [...previous.steps, step] }),
        query: ({ rewritten, search_query }) => {
          if (rewritten) setDraft((previous) => previous && { ...previous, query: search_query })
        },
      }) : await chat.ask(auth, id, body, controller.signal)
      if (controller.signal.aborted) return
      if (response.search_query && response.search_query !== message) setRewrittenQuery(response.search_query)
      transcript.replace([...transcript.data, response.user_message, response.assistant_message])
      setQuestion('')
    } catch (error) {
      if (!controller.signal.aborted) setSendError(errorMessage(error))
    } finally {
      if (request.current === controller) {
        request.current = null
        setDraft(null)
        onAnsweringChange(id, false)
        transcript.reload()
        onUpdated()
      }
    }
  }

  function stop() {
    request.current?.abort()
    setNotice('Stopped waiting for the answer. Check the refreshed transcript before sending again.')
  }

  return <div className="ask-conversation-layout" data-canvas={canvasOpen ? 'open' : 'closed'}>
  <section className="ask-conversation" aria-label="Conversation">
    <div className="ask-transcript-wrap">
      <div ref={scrollbox} className="ask-transcript conversation-scrollbar"
        onScroll={(event) => {
          const element = event.currentTarget
          const nearLatest = element.scrollHeight - element.scrollTop - element.clientHeight < 96
          shouldFollow.current = nearLatest
          setAwayFromLatest(!nearLatest)
        }}>
        <div className="ask-messages">
          <Problem retry={transcript.reload}>{transcript.error}</Problem>
          {transcript.loading && <Loading>Loading transcript…</Loading>}
          {transcript.data?.length === 0 && !draft && <div className="ask-empty">
            <span className="ask-brand ask-empty-mark"><BookOpen size={26} aria-hidden /></span>
            <h2>What would you like to know?</h2>
            <p>Ask a question about your indexed documents.</p>
          </div>}
          {transcript.data?.map((message) => message.role === 'assistant' ? <Answer key={message.id} auth={auth} message={message} />
            : <UserMessage key={message.id} content={message.content} timestamp={message.created_at} />)}
          {draft && <>
            <UserMessage content={draft.question} />
            <article className="ask-answer" aria-label="Answer in progress">
              <AnswerHeading />
              {draft.query && <p className="workspace-muted text-sm">Searching for “{draft.query}”</p>}
              <AgentActivity steps={draft.steps} />
              {draft.content ? <AnswerMarkdown content={draft.content} citations={draft.citations} />
                : <Loading>{draft.steps.at(-1)?.summary ?? 'Preparing answer…'}</Loading>}
              <Sources citations={draft.citations} />
            </article>
          </>}
          {rewrittenQuery && <p className="workspace-muted text-xs">Last retrieval query: {rewrittenQuery}</p>}
        </div>
      </div>
      {awayFromLatest && <button className="ask-icon ask-latest" type="button" title="Jump to latest"
        aria-label="Jump to latest" onClick={() => {
          shouldFollow.current = true
          if (scrollbox.current) scrollbox.current.scrollTop = scrollbox.current.scrollHeight
        }}><ArrowDown size={18} aria-hidden /></button>}
    </div>
    <div className="ask-compose-area">
      <Problem>{sendError}</Problem>
      {notice && <p className="workspace-muted pb-1 text-sm" role="status">{notice}</p>}
      <div className="ask-composer">
        <form id="ask-question" className="ask-composer-input" onSubmit={(event) => {
          event.preventDefault()
          void send()
        }}>
          <label className="sr-only" htmlFor="ask-question-input">Question</label>
          <textarea id="ask-question-input" value={question} onChange={(event) => setQuestion(event.target.value)}
            maxLength={4000} placeholder="What would you like to know?" rows={2} readOnly={Boolean(draft)} required
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault()
                event.currentTarget.form?.requestSubmit()
              }
            }} />
          {latestAnswer && pdfGroups.length > 0 && <button ref={canvasToggle} className="ask-icon ask-canvas-toggle" type="button"
            aria-label="Cited pages" title="Cited pages" aria-expanded={canvasOpen}
            aria-controls={canvasOpen ? 'ask-cited-pages' : undefined}
            onClick={() => setCanvasPreference({ answerId: latestAnswer.id, open: !canvasOpen })}>
            <PanelRight size={18} aria-hidden />
          </button>}
          {draft && stream
            ? <button type="button" className="ask-icon ask-send" aria-label="Stop response" title="Stop response" onClick={stop}>
              <Square size={15} fill="currentColor" aria-hidden />
            </button>
            : <button className="ask-icon ask-send" type="submit" aria-label="Send question" title="Send question"
              disabled={Boolean(draft) || !question.trim() || !transcript.data}>
              <ArrowUp size={20} aria-hidden />
            </button>}
        </form>
        <div className="ask-composer-tools">
          {sidebarToggle}
          <details ref={options} className="ask-composer-menu" onToggle={(event) => {
            if (event.currentTarget.open) setShowOptions(true)
          }}>
            <summary className="ask-tool"><Paperclip size={17} aria-hidden /> Answer options{selected.length > 0 && ` · ${selected.length}`}</summary>
            <fieldset className="ask-popover workspace-stack" disabled={Boolean(draft)}>
              <legend className="sr-only">Answer options</legend>
              <div className="workspace-fields">
                <label className="ws-field">Mode<select value={mode} onChange={(event) => setMode(event.target.value as ChatMode)}>
                  <option value="rag">RAG</option><option value="agent">Agent</option>
                </select></label>
                <label className="ws-field">Context passages<input name="top_k" form="ask-question" type="number" min="1"
                  max="20" placeholder="Server default" value={topK} onChange={(event) => setTopK(event.target.value)}
                  onInvalid={() => { if (options.current) options.current.open = true }} /></label>
              </div>
              <label className="workspace-actions text-sm"><input type="checkbox" checked={stream} onChange={(event) => setStream(event.target.checked)} /> Stream answers</label>
              {documents.loading && <Loading>Loading indexed documents…</Loading>}
              <Problem retry={documents.reload}>{documents.error}</Problem>
              {documents.data && <DocumentSelection documents={documents.data.filter((document) => document.status === 'completed')}
                selected={selected} setSelected={setSelected} />}
            </fieldset>
          </details>
          {citedDocuments.loading && <span className="workspace-muted text-xs">Finding cited pages…</span>}
          {(citedDocuments.error || citedDocuments.data?.failed) && <button type="button" className="ask-tool" onClick={citedDocuments.reload}>Retry cited pages</button>}
        </div>
      </div>
    </div>
  </section>
  {canvasOpen && latestAnswer && <>
    <button className="ask-pdf-scrim" type="button" aria-label="Dismiss cited pages" onClick={closeCanvas} />
    <Suspense fallback={<aside className="ask-pdf-panel"><Loading>Loading cited pages…</Loading></aside>}>
      <CitedPdfCanvas key={latestAnswer.id} auth={auth} groups={pdfGroups} onClose={closeCanvas} />
    </Suspense>
  </>}
  </div>
}
