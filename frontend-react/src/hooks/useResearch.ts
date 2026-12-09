import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from '../api/client'
import { commandResearch, getResearch, getResearchEvents, getResearchResult, submitResearch } from '../api/research'
import type { ResearchAction, ResearchEvent, ResearchPage, ResearchRequest, ResearchRun } from '../types/research'

const configuredInterval = Number(import.meta.env.VITE_RESEARCH_POLL_MS)
const pollInterval = Number.isFinite(configuredInterval) && configuredInterval > 0
  ? Math.max(350, Math.min(10_000, configuredInterval)) : 1_000
const maxFailures = 4
const eventLimit = 128

interface PendingSubmission {
  key: string
  request: ResearchRequest
}

interface ResearchSession {
  id?: string
  pending?: PendingSubmission
}

export function isResearchActive(run: ResearchRun | null): boolean {
  return run !== null && ['queued', 'running', 'cancelling'].includes(run.state)
}

function restore(key: string): ResearchSession {
  try {
    return JSON.parse(sessionStorage.getItem(key) ?? '{}') ?? {}
  } catch {
    return {}
  }
}

function remember(key: string, session: ResearchSession) {
  try {
    if (session.id || session.pending) sessionStorage.setItem(key, JSON.stringify(session))
    else sessionStorage.removeItem(key)
  } catch {
    // Research is still usable when browser storage is disabled.
  }
}

function message(error: unknown): string {
  return error instanceof ApiError ? error.detail : 'The research request could not be completed. Try again.'
}

function isTransient(error: unknown): boolean {
  return error instanceof ApiError && [0, 429, 502, 503, 504].includes(error.status)
}

export function useResearch(token: string, userId: number) {
  const storageKey = `document-library.research.${userId}`
  const [session, setSession] = useState(() => restore(storageKey))
  const [run, setRun] = useState<ResearchRun | null>(null)
  const [events, setEvents] = useState<ResearchEvent[]>([])
  const [truncated, setTruncated] = useState(false)
  const [result, setResult] = useState<ResearchPage | null>(null)
  const [selectedPage, setSelectedPage] = useState<number | null>(null)
  const [requestedPage, setRequestedPage] = useState<number | null>(null)
  const [resultLoading, setResultLoading] = useState(false)
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState<string | null>(null)
  const [pollFailed, setPollFailed] = useState(false)
  const [pollCycle, setPollCycle] = useState(0)
  const [resultCycle, setResultCycle] = useState(0)
  const cursor = useRef(0)
  const fetchGeneration = useRef(0)
  const initialPending = useRef(session.pending)
  const mutation = useRef<AbortController | null>(null)
  const pending = useRef(session.pending)
  const runId = session.id

  useEffect(() => () => {
    mutation.current?.abort()
    mutation.current = null
  }, [token, storageKey])

  const store = useCallback((next: ResearchSession) => {
    pending.current = next.pending
    remember(storageKey, next)
    setSession(next)
  }, [storageKey])

  const submit = useCallback(async (request: ResearchRequest) => {
    if (mutation.current) return
    const previous = pending.current
    const submission = previous && JSON.stringify(previous.request) === JSON.stringify(request)
      ? previous : { key: crypto.randomUUID(), request }
    const controller = new AbortController()
    mutation.current = controller
    fetchGeneration.current += 1
    store({ id: runId, pending: submission })
    setBusy(true)
    setProblem(null)
    try {
      const started = await submitResearch(token, request, submission.key, controller.signal)
      if (controller.signal.aborted) return
      if (started.run_id !== runId) {
        cursor.current = 0
        setEvents([])
        setTruncated(false)
        setResult(null)
        setSelectedPage(null)
        setRequestedPage(null)
      }
      initialPending.current = undefined
      setRun(started)
      setPollFailed(false)
      store({ id: started.run_id })
      setPollCycle((cycle) => cycle + 1)
    } catch (error) {
      if (controller.signal.aborted) return
      if (!isTransient(error)) {
        initialPending.current = undefined
        store({ id: runId })
      }
      setProblem(message(error))
    } finally {
      if (!controller.signal.aborted) {
        mutation.current = null
        setBusy(false)
      }
    }
  }, [runId, store, token])

  // Replay a submission whose acknowledgement was lost before a tab reload.
  useEffect(() => {
    if (initialPending.current) void submit(initialPending.current.request)
  }, [submit, token])

  useEffect(() => {
    if (!runId || busy) return
    const controller = new AbortController()
    const { signal } = controller
    let timer: ReturnType<typeof setTimeout> | undefined
    let failures = 0
    const generation = fetchGeneration.current
    const stale = () => signal.aborted || generation !== fetchGeneration.current

    async function poll(id: string) {
      try {
        const status = await getResearch(token, id, signal)
        if (stale()) return
        setRun(status)
        const page = await getResearchEvents(token, id, cursor.current, signal)
        if (stale()) return
        failures = 0
        cursor.current = page.next_after
        if (page.history_truncated) setTruncated(true)
        if (page.events.length) {
          setEvents((previous) => {
            const latest = previous.at(-1)?.sequence ?? 0
            const added = page.events.filter((event) => event.sequence > latest)
            return [...previous, ...added].slice(-eventLimit)
          })
        }
        setPollFailed(false)
        if (isResearchActive(status) || page.has_more) {
          timer = setTimeout(() => void poll(id), page.has_more ? 0 : pollInterval)
        }
      } catch (error) {
        if (stale()) return
        failures += 1
        if (isTransient(error) && failures < maxFailures) {
          const retryAfter = error instanceof ApiError ? (error.retryAfter ?? 0) * 1000 : 0
          const delay = Math.min(20_000, Math.max(pollInterval * 2 ** failures, retryAfter))
          timer = setTimeout(() => void poll(id), delay)
          return
        }
        setProblem(message(error))
        if (error instanceof ApiError && (error.status === 404 || error.status === 410 || error.status === 401)) {
          store({})
          setResult(null)
          setRun((previous) => error.status === 410 && previous ? {
            ...previous, state: 'expired', continuation: null, pages_available: 0, preview_available: false,
          } : null)
        } else {
          setPollFailed(true)
        }
      }
    }

    void poll(runId)
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [busy, pollCycle, runId, store, token])

  const desiredPage = !run ? null
    : requestedPage !== null && requestedPage <= run.pages_available ? requestedPage
      : run.pages_available > 0 ? Math.max(1, Math.min(selectedPage ?? 1, run.pages_available))
        : run.preview_available ? 0 : null
  const resultRevision = run?.revision

  useEffect(() => {
    if (!runId || desiredPage === null || busy) return
    const controller = new AbortController()
    const generation = fetchGeneration.current
    const stale = () => controller.signal.aborted || generation !== fetchGeneration.current
    setResultLoading(true)
    void getResearchResult(token, runId, desiredPage, controller.signal).then((page) => {
      if (stale()) return
      setResult(page)
      if (page.page > 0) setSelectedPage(page.page)
      if (page.page === requestedPage) setRequestedPage(null)
    }).catch((error: unknown) => {
      if (stale()) return
      setResult(null)
      setProblem(message(error))
    }).finally(() => {
      if (!stale()) setResultLoading(false)
    })
    return () => controller.abort()
  }, [busy, desiredPage, resultCycle, resultRevision, runId, token, requestedPage])

  async function act(action: ResearchAction) {
    if (!run || mutation.current) return
    const controller = new AbortController()
    mutation.current = controller
    fetchGeneration.current += 1
    setBusy(true)
    setProblem(null)
    try {
      const updated = await commandResearch(token, run, action, controller.signal)
      if (controller.signal.aborted) return
      if (action === 'next-page') setRequestedPage(run.pages_available + 1)
      setRun(updated)
      setPollFailed(false)
    } catch (error) {
      if (!controller.signal.aborted) setProblem(message(error))
    } finally {
      if (!controller.signal.aborted) {
        mutation.current = null
        setBusy(false)
        setPollCycle((cycle) => cycle + 1)
      }
    }
  }

  function selectPage(page: number) {
    setRequestedPage(null)
    setSelectedPage(page)
  }

  function retry() {
    setProblem(null)
    setPollFailed(false)
    if (pending.current) {
      void submit(pending.current.request)
    } else {
      setPollCycle((cycle) => cycle + 1)
      setResultCycle((cycle) => cycle + 1)
    }
  }

  return {
    run, runId, events, truncated, busy, problem, pollFailed,
    resultLoading: desiredPage !== null && resultLoading,
    result: desiredPage === null ? null : result,
    pendingRequest: session.pending?.request,
    submit, act, selectPage, retry,
  }
}
