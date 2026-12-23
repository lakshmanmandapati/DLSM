import type { ChunkOptions } from '../../types/document'

export function ChunkSettings({ defaults, expanded = false }: { defaults?: ChunkOptions; expanded?: boolean }) {
  return <details className="ws-details" open={expanded ? true : undefined}>
    <summary>Chunking options</summary>
    <div className="workspace-fields mt-3">
      <label className="ws-field">Strategy
        <select name="chunk_strategy" defaultValue={defaults?.chunk_strategy ?? ''}>
          <option value="">{defaults ? 'Keep current strategy' : 'Use server default'}</option>
          <option value="layout_recursive">Layout-aware recursive</option>
          <option value="topic">Topic-aware sections</option>
          <option value="fixed_size">Fixed size</option>
          <option value="sentence">Sentence</option>
          <option value="markdown">Markdown sections</option>
        </select>
      </label>
      <label className="ws-field">Chunk size
        <input type="number" name="chunk_size" min="50" max="4000" defaultValue={defaults?.chunk_size} placeholder="Default" />
      </label>
      <label className="ws-field">Chunk overlap
        <input type="number" name="chunk_overlap" min="0" max="1000" defaultValue={defaults?.chunk_overlap} placeholder="Default" />
      </label>
    </div>
    <p className="workspace-muted mt-2 text-sm">Overlap must be smaller than the chunk size.</p>
  </details>
}
