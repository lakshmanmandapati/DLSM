import type { DocumentFileType } from './document'

export interface ResearchRequest {
  question: string
  document_ids?: number[]
  pinned_versions?: { document_id: number; version_id: number }[]
  restrictions?: {
    collection_id?: number
    file_types?: DocumentFileType[]
    exclude_archived?: boolean
  }
}

export type RunState =
  | 'queued' | 'running' | 'awaiting_continuation' | 'completed' | 'failed'
  | 'cancelling' | 'cancelled' | 'interrupted' | 'expired'
export type AnswerStatus =
  | 'complete' | 'partial' | 'insufficient_evidence' | 'clarification_required' | 'unavailable'
export type ResearchAction = 'continue' | 'next-page' | 'cancel'

export interface ResearchRun {
  run_id: string
  question: string
  state: RunState
  revision: number
  created_at: string
  expires_at: string
  answer_status: AnswerStatus | null
  continuation: 'research' | 'presentation' | null
  preview_available: boolean
  pages_available: number
  error: { code: string; retryable: boolean } | null
}

export interface ResearchEvent {
  sequence: number
  kind: string
  at: string
  operation: string | null
  count: number | null
}

export interface ResearchEvents {
  events: ResearchEvent[]
  next_after: number
  history_truncated: boolean
  has_more: boolean
}

export interface ResearchCitation {
  evidence_id: string
  document_id: number
  document_name: string
  version_id: number
  page_number: number
  quote: string
  start_offset: number
  end_offset: number
  associations: { kind: 'record' | 'field' | 'operation' | 'claim'; subject_id: string; field: string | null }[]
}

export interface ResearchValue {
  kind: 'text' | 'identifier' | 'integer' | 'decimal' | 'boolean' | 'date' | 'datetime' | 'time' | 'duration'
  value: string | boolean
  unit: string | null
}

export interface ResearchCell {
  field: string
  status: 'found' | 'absent_in_examined_content' | 'uncertain' | 'conflicting' | 'not_examined' | 'extraction_failed'
  candidates: { raw: string; normalized: ResearchValue | null; evidence_ids: string[] }[]
}

export interface ResearchCalculation {
  calculation_id: string
  qualifier: 'final' | 'known_subtotal' | 'incomplete'
  evidence_ids: string[]
  supporting_evidence_truncated: boolean
  result: {
    operation: 'count_records' | 'aggregate_values' | 'compare_records'
    label: string
    group: ResearchValue[]
    field: string | null
    value: ResearchValue | null
    examined: number
    included: number
    excluded: number
    missing: number
    incompatible: number
    support_count: number
    documents_remaining: number | null
    reason: 'missing' | 'incompatible' | 'ambiguous' | 'undefined' | null
  }
}

export interface ResearchCoverage {
  research: {
    total_documents: number | null
    selected_versions: number | null
    documents_evaluated: number
    documents_remaining: number | null
    documents_unavailable: number
    versions_evaluated: number
    fully_examined_pages: number
    partially_examined_pages: number
    failed_pages: number
    unprocessed_pages: number
    blank_pages: number
    unreadable_pages: number
    missing_pages: number
    budget_limited: boolean
    failed_operations: number
    enumeration: string
    content: string
    fields: string
    records: string
  }
  research_budget_exhaustion: string[]
  require_full_scope: boolean
  supported_fields: string[]
  unresolved_fields: string[]
  records_validated: number
  records_considered: number
  evidence_validated: number
  evidence_rejected: number
  synthesis_limited: boolean
}

export interface ResearchPage {
  page: number
  presentation: 'preview' | 'final_page'
  result_offset: number
  status: AnswerStatus
  output_format: string | null
  answer_text: string | null
  columns: string[]
  records: {
    record_id: string
    document_id: number
    version_id: number
    cells: ResearchCell[]
    evidence_ids: string[]
    identity: 'anchored' | 'ambiguous'
    inclusion: 'included' | 'excluded' | 'unknown'
  }[]
  documents: {
    document_id: number
    version_id: number | null
    name: string
    inclusion: 'included' | 'excluded' | 'unknown' | 'not_evaluated'
    classifications: {
      status: 'identified' | 'mixed' | 'uncertain' | 'unknown'
      category: string | null
      document_type: string | null
    }[]
    evidence_ids: string[]
  }[]
  calculations: ResearchCalculation[]
  claims: {
    claim_id: string
    kind: 'source_statement' | 'interpretation' | 'calculation'
    text: string
    evidence_ids: string[]
    calculation_id: string | null
    qualified: boolean
  }[]
  citations: ResearchCitation[]
  coverage: ResearchCoverage | null
  limitations: string[]
  insufficiency: string[]
  clarifications: string[]
}

export interface SourceWindow {
  document_id: number
  document_name: string
  version_id: number
  version_number: number
  page_number: number
  status: 'extracted' | 'ocr_extracted' | 'unreadable'
  offset: number
  total_characters: number
  text: string
  citation: ResearchCitation | null
}
