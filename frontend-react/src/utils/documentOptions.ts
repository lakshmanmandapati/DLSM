import type { ChunkOptions, ChunkStrategy, DocumentRecord } from '../types/document'

export function readChunkSettings(form: HTMLFormElement): ChunkOptions {
  const values = new FormData(form)
  const strategy = values.get('chunk_strategy')
  const size = values.get('chunk_size')
  const overlap = values.get('chunk_overlap')
  return {
    chunk_strategy: strategy ? strategy as ChunkStrategy : undefined,
    chunk_size: size ? Number(size) : undefined,
    chunk_overlap: overlap ? Number(overlap) : undefined,
  }
}

export function isProcessing(document: DocumentRecord) {
  return document.status === 'pending' || document.status === 'processing'
}

export function isAnalyzingInformation(document: DocumentRecord) {
  const state = document.meta_data.information_job?.state
  return state === 'queued' || state === 'running'
}

export function canReindexDocument(document: DocumentRecord) {
  const paused = document.status === 'pending' && document.meta_data.progress?.stage === 'paused'
  return !document.meta_data.quarantined && (!isProcessing(document) || paused)
}
