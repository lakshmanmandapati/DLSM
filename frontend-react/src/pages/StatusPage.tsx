import { API_BASE_URL, ApiError, apiRequest } from '../api/client'
import { Loading, PageHeading, Problem } from '../components/workspace/Workspace'
import { useResource } from '../hooks/useResource'

interface Health {
  status: string
  project_name: string
  environment: string
  llm: { provider: string; model: string; api_key_configured: boolean }
  embeddings: { provider: string; dimension: number }
}
interface Readiness {
  status: string
  ingestion_mode: string
  components: Record<string, { status: string; latency_ms?: number }>
}

export function StatusPage() {
  const health = useResource('health', (signal) => apiRequest<Health>('/health', { signal }))
  const readiness = useResource('readiness', async (signal) => {
    const response = await fetch(API_BASE_URL + '/health/ready', { signal })
    if (!response.ok && response.status !== 503) throw new ApiError(response.status, 'Could not read API readiness.')
    return response.json() as Promise<Readiness>
  })
  return <div className="workspace">
    <PageHeading title="System status" actions={<button className="ws-button" onClick={() => { health.reload(); readiness.reload() }}>Refresh status</button>} />
    <div className="workspace-grid">
      <section className="workspace-panel workspace-stack">
        <h2>Document API</h2>
        <Problem retry={health.reload}>{health.error}</Problem>
        {health.loading && <Loading>Checking API health…</Loading>}
        {health.data && <dl className="text-sm">
          <div className="ws-row"><dt>Status</dt><dd>{health.data.status}</dd></div>
          <div className="ws-row"><dt>Environment</dt><dd>{health.data.environment}</dd></div>
          <div className="ws-row">
            <dt>Language model</dt>
            <dd>{health.data.llm.provider === 'mock' ? 'Demo mode (configured)'
              : !health.data.llm.api_key_configured ? 'Demo mode (backend has no Groq key)'
                : `Groq · ${health.data.llm.model}`}</dd>
          </div>
          <div className="ws-row"><dt>Embeddings</dt><dd>{health.data.embeddings.provider} · {health.data.embeddings.dimension} dimensions</dd></div>
        </dl>}
      </section>
      <section className="workspace-panel workspace-stack">
        <h2>Readiness</h2>
        <Problem retry={readiness.reload}>{readiness.error}</Problem>
        {readiness.loading && <Loading>Checking service dependencies…</Loading>}
        {readiness.data && <>
          <p role="status" className="font-semibold">{readiness.data.status} · {readiness.data.ingestion_mode} ingestion</p>
          <dl className="text-sm">{Object.entries(readiness.data.components ?? {}).map(([name, check]) => <div className="ws-row" key={name}>
            <dt>{name.replaceAll('_', ' ')}</dt><dd>{check.status}{check.latency_ms !== undefined && ` · ${check.latency_ms} ms`}</dd>
          </div>)}</dl>
        </>}
      </section>
    </div>
  </div>
}
