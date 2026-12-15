import { useId, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { getEmbeddingMap, getRepository } from '../api/documents'
import { Empty, Loading, PageHeading, Problem } from '../components/workspace/Workspace'
import { useAuth } from '../context/useAuth'
import { useResource } from '../hooks/useResource'
import type { EmbeddingMap } from '../types/document'
import { sourceHref } from '../utils/source'

const colors = ['#6556d0', '#087f72', '#bc5b18', '#b24278', '#2c76bb', '#687b26', '#417490']

export function EmbeddingMapPage() {
  const { id } = useParams()
  const { authorization } = useAuth()
  const map = useResource(id && authorization ? id : null, async (signal) => {
    const [repository, embeddings] = await Promise.all([
      getRepository(authorization!, id!, signal), getEmbeddingMap(authorization!, id!, signal),
    ])
    return { repository, embeddings }
  })
  return <div className="workspace">
    <PageHeading title="Embedding map" description={map.data?.repository.name}
      actions={<Link className="ws-button" to={`/?repository=${id ?? ''}`}>Back to repository</Link>} />
    <Problem retry={map.reload}>{map.error}</Problem>
    {map.loading && <Loading>Projecting indexed passages…</Loading>}
    {map.data && <EmbeddingPlot key={id} map={map.data.embeddings} />}
  </div>
}

function EmbeddingPlot({ map }: { map: EmbeddingMap }) {
  const [yaw, setYaw] = useState(20)
  const [pitch, setPitch] = useState(12)
  const [filter, setFilter] = useState('')
  const [selected, setSelected] = useState('')
  const choiceId = useId()
  const documents = [...new Map(map.points.map((point) => [point.document_id, point.filename]))]
  const colorByDocument = new Map(documents.map(([id], index) => [id, colors[index % colors.length]]))
  const visible = filter ? map.points.filter((point) => point.document_id === filter) : map.points
  const scale = Math.max(0.0001, ...map.points.map((point) => Math.hypot(point.x, point.y, point.z)))
  const horizontal = yaw * Math.PI / 180
  const vertical = pitch * Math.PI / 180
  const foreground = visible.find((point) => point.chunk_id === selected)
  const projected = visible.map((point) => {
    const x = point.x * Math.cos(horizontal) - point.z * Math.sin(horizontal)
    const z = point.x * Math.sin(horizontal) + point.z * Math.cos(horizontal)
    const y = point.y * Math.cos(vertical) - z * Math.sin(vertical)
    const depth = point.y * Math.sin(vertical) + z * Math.cos(vertical)
    return { point, x: 50 + 44 * x / scale, y: 50 - 44 * y / scale, depth }
  }).sort((a, b) => a.depth - b.depth)

  if (!map.points.length) return <Empty>No embeddings are available yet. Open this map again after indexing finishes.</Empty>
  return <section className="workspace-panel workspace-stack">
    <div>
      <h2>{map.points.length}{map.truncated && ` of ${map.total}`} embedded passages</h2>
      <p className="workspace-muted text-sm">Rotate the three-dimensional projection and select a dot to open its passage.</p>
      {!!map.explained_variance.length && <p className="workspace-muted text-sm">
        Explained variance by axis · {map.explained_variance.map((value) => `${(100 * value).toFixed(1)}%`).join(' / ')}
      </p>}
    </div>
    <div className="workspace-fields">
      <label className="ws-field">Document<select value={filter} onChange={(event) => {
        setFilter(event.target.value)
        setSelected('')
      }}>
        <option value="">All documents</option>
        {documents.map(([id, filename]) => <option key={id} value={id}>{filename}</option>)}
      </select></label>
      <label className="ws-field">Horizontal rotation<input type="range" min="-180" max="180" value={yaw}
        onChange={(event) => setYaw(Number(event.target.value))} /></label>
      <label className="ws-field">Vertical rotation<input type="range" min="-90" max="90" value={pitch}
        onChange={(event) => setPitch(Number(event.target.value))} /></label>
    </div>
    <div className="ws-embedding-plot" aria-hidden="true">
      {projected.map(({ point, x, y }) => <button key={point.chunk_id} type="button" tabIndex={-1}
        className={`ws-embedding-point ${selected === point.chunk_id ? 'ws-embedding-selected' : ''}`}
        style={{ left: `${x}%`, top: `${y}%`, backgroundColor: colorByDocument.get(point.document_id) }}
        title={point.filename} onClick={() => setSelected(point.chunk_id)} />)}
    </div>
    <label className="ws-field" htmlFor={choiceId}>Select a passage
      <select id={choiceId} value={foreground?.chunk_id ?? ''} onChange={(event) => setSelected(event.target.value)}>
        <option value="">Choose a passage</option>
        {visible.map((point, index) => <option key={point.chunk_id} value={point.chunk_id}>{index + 1}. {point.filename} · {point.snippet}</option>)}
      </select>
    </label>
    {foreground && <article className="workspace-panel workspace-tint">
      <Link to={sourceHref(foreground.document_id, foreground.chunk_id)}>{foreground.filename}</Link>
      <p className="ws-quote">{foreground.snippet}</p>
    </article>}
  </section>
}
