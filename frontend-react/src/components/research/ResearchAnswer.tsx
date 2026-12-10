import { ArrowUpRight, ChevronLeft, ChevronRight, FileText } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router-dom'
import type {
  ResearchPage, ResearchCitation, ResearchCell, ResearchCoverage, ResearchRun, ResearchValue,
} from '../../types/research'

const panel = 'rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6'
const button = 'inline-flex items-center gap-1.5 rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50'
const statusNames = {
  complete: 'Answer',
  partial: 'Partial answer',
  insufficient_evidence: 'Insufficient evidence',
  clarification_required: 'Clarification needed',
  unavailable: 'Answer unavailable',
}
const cellNames: Record<ResearchCell['status'], string> = {
  found: 'Found',
  absent_in_examined_content: 'Missing in examined content',
  uncertain: 'Uncertain',
  conflicting: 'Conflicting values',
  not_examined: 'Not examined',
  extraction_failed: 'Could not extract',
}
const limitationNames: Record<string, string> = {
  incomplete_scope: 'Some sources remain unexamined.',
  unreadable_content: 'Some pages could not be read.',
  missing_content: 'Some source content was unavailable.',
  unresolved_fields: 'Some requested fields could not be established.',
  conflicting_values: 'Sources give conflicting values.',
  uncertain_associations: 'Some values could not be assigned to a specific record.',
  rejected_evidence: 'Some evidence could not be verified.',
  unverified_records: 'Some records could not be verified.',
  research_budget: 'Research reached a processing limit.',
  answer_budget: 'Answer preparation reached a processing limit.',
  provider_budget: 'The request exceeds the configured model budget. Narrow the question or source scope.',
  provider_configuration: 'The model service budget is not configured. Contact the service administrator.',
  provider_cooldown: 'The model service is cooling down after a rate limit. Retry shortly.',
  narrative_omitted: 'The narrative summary could not be prepared.',
  unsupported_claims: 'There was insufficient support for some claims.',
  incomplete_calculation: 'Some calculations have incomplete inputs.',
  research_evidence_sampled: 'The narrative uses a sample of the available evidence.',
  continuation_required: 'Additional research is available.',
  presentation_limited: 'Some results exceeded the display limits.',
  technical_failure: 'A technical problem interrupted processing.',
  unresolved_classifications: 'Some documents lack a conclusive current classification.',
}
const insufficiencyNames: Record<string, string> = {
  no_relevant_evidence: 'The examined content did not provide relevant evidence.',
  unsupported_fields: 'The examined sources did not establish the requested fields.',
  unreadable_content: 'The relevant source content could not be read.',
  rejected_evidence: 'The proposed evidence could not be verified.',
  conflicting_values: 'The available evidence contains conflicting values.',
  unresolved_associations: 'The evidence could not be linked reliably to the requested records.',
  unsupported_claims: 'The examined sources did not support a reliable answer.',
}

function valueText(value: ResearchValue) {
  return [String(value.value), value.unit].filter((part) => part !== null && part !== '').join(' ')
}

function sourceHref(runId: string, answerPage: number, citation: ResearchCitation) {
  const query = new URLSearchParams({
    run: runId, result: String(answerPage), evidence: citation.evidence_id,
  })
  return `/documents/${citation.document_id}/versions/${citation.version_id}/pages/${citation.page_number}?${query}`
}

function CitationLinks({ ids, sources, runId, page }: {
  ids: string[]
  sources: Map<string, { citation: ResearchCitation; number: number }>
  runId: string
  page: number
}) {
  return ids.length ? (
    <span className="inline-flex flex-wrap gap-1 align-middle">
      {ids.map((id) => {
        const item = sources.get(id)
        return item && (
          <Link key={id} to={sourceHref(runId, page, item.citation)}
            className="rounded bg-indigo-50 px-1.5 py-0.5 text-xs font-semibold tabular-nums text-indigo-700 hover:bg-indigo-100 hover:underline"
            aria-label={`Source ${item.number}, ${item.citation.document_name}, page ${item.citation.page_number}`}>
            [{item.number}]
          </Link>
        )
      })}
    </span>
  ) : null
}

function Coverage({ coverage }: { coverage: ResearchCoverage }) {
  const data = coverage.research
  const metrics = [
    { label: 'Documents examined', value: data.total_documents === null
      ? String(data.documents_evaluated) : `${data.documents_evaluated} of ${data.total_documents}` },
    { label: 'Versions examined', value: data.selected_versions === null
      ? data.versions_evaluated : `${data.versions_evaluated} of ${data.selected_versions}` },
    { label: 'Pages fully examined', value: data.fully_examined_pages },
    { label: 'Records validated', value: `${coverage.records_validated} of ${coverage.records_considered}` },
    { label: 'Evidence spans verified', value: coverage.evidence_validated },
  ]
  return (
    <section className={panel} aria-labelledby="research-coverage">
      <h3 id="research-coverage" className="text-base font-semibold text-slate-900">Research coverage</h3>
      <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-3">
        {metrics.map(({ label, value }) => (
          <div key={label}>
            <dt className="text-xs font-medium text-slate-600">{label}</dt>
            <dd className="mt-0.5 text-sm font-semibold tabular-nums text-slate-900">{value}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-3 text-xs leading-relaxed text-slate-600">
        {data.documents_remaining === null ? 'Documents remaining unknown' : `${data.documents_remaining} documents remaining`}
        {' · '}{data.documents_unavailable} unavailable documents
        {' · '}{data.partially_examined_pages} partly examined pages
        {data.failed_pages > 0 && ` · ${data.failed_pages} pages with failed extraction`}
        {data.unprocessed_pages > 0 && ` · ${data.unprocessed_pages} unprocessed pages`}
        {' · '}{data.unreadable_pages} unreadable pages
        {' · '}{data.missing_pages} missing pages
        {' · '}{data.blank_pages} blank pages
      </p>
      {coverage.unresolved_fields.length > 0 && (
        <p className="mt-2 text-sm text-slate-700">Unresolved fields include {coverage.unresolved_fields.join(', ')}.</p>
      )}
      {coverage.research_budget_exhaustion.length > 0 && (
        <p className="mt-2 text-sm text-slate-700">
          Limits reached include {coverage.research_budget_exhaustion.map((reason) =>
            reason === 'results' ? 'results per page' : reason.replaceAll('_', ' ')).join(', ')}.
        </p>
      )}
    </section>
  )
}

function Sources({ citations, runId, page }: { citations: ResearchCitation[]; runId: string; page: number }) {
  const [visible, setVisible] = useState(12)
  return (
    <section className={panel} aria-labelledby="research-sources">
      <h3 id="research-sources" className="text-base font-semibold text-slate-900">Sources</h3>
      <ol className="mt-3 space-y-2">
        {citations.slice(0, visible).map((citation, index) => (
          <li key={citation.evidence_id} className="rounded-lg border border-slate-200">
            <details>
              <summary className="cursor-pointer px-3 py-2 text-sm text-slate-800">
                <span className="font-medium">[{index + 1}] {citation.document_name}</span>
                <span className="ml-2 text-xs text-slate-600">Page {citation.page_number} · Version ID {citation.version_id}</span>
              </summary>
              <div className="space-y-2 border-t border-slate-100 px-3 py-2">
                <blockquote className="whitespace-pre-wrap break-words text-sm leading-relaxed text-slate-700">{citation.quote}</blockquote>
                <Link className="inline-flex items-center gap-1 text-sm font-semibold text-indigo-700 hover:underline"
                  to={sourceHref(runId, page, citation)}>
                  Open cited page <ArrowUpRight size={14} aria-hidden />
                </Link>
              </div>
            </details>
          </li>
        ))}
      </ol>
      {visible < citations.length && (
        <button type="button" className={`mt-3 ${button}`} onClick={() => setVisible((count) => count + 12)}>
          Show more sources ({visible} of {citations.length} shown)
        </button>
      )}
    </section>
  )
}

export function ResearchAnswer({ answer, run, busy, selectPage, nextPage }: {
  answer: ResearchPage
  run: ResearchRun
  busy: boolean
  selectPage: (page: number) => void
  nextPage: () => void
}) {
  const sources = new Map(answer.citations.map((citation, index) =>
    [citation.evidence_id, { citation, number: index + 1 }]))
  const links = (ids: string[]) => <CitationLinks ids={ids} sources={sources} runId={run.run_id} page={answer.page} />
  const nextCached = answer.page < run.pages_available
  const hasNextPage = nextCached || run.continuation === 'presentation'
  const pageControls = answer.page > 0 && (run.pages_available > 1 || hasNextPage)
  return (
    <section className="min-w-0 space-y-4" aria-label="Research answer">
      <article className={panel}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-lg font-semibold tracking-tight text-slate-900">{statusNames[answer.status]}</h2>
          {answer.presentation === 'preview' && answer.status === 'partial' && (
            <span className="rounded-full bg-amber-50 px-2.5 py-1 text-xs font-medium text-amber-800">Cumulative preview</span>
          )}
        </div>
        {answer.answer_text && answer.answer_text !== answer.claims.map((claim) => claim.text).join(' ') && (
          <p className="mt-2 whitespace-pre-wrap break-words text-sm leading-relaxed text-slate-800">{answer.answer_text}</p>
        )}
        {answer.clarifications.length > 0 && (
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-700">
            {answer.clarifications.map((question) => <li key={question}>{question}</li>)}
          </ul>
        )}
        {answer.insufficiency.length > 0 && (
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-slate-700">
            {answer.insufficiency.map((reason) => <li key={reason}>{insufficiencyNames[reason] ?? reason.replaceAll('_', ' ')}</li>)}
          </ul>
        )}
        {answer.claims.length > 0 && (
          <ul className="mt-3 space-y-2 border-l-2 border-indigo-100 pl-3 text-sm leading-relaxed text-slate-700"
            aria-label="Supported claims">
            {answer.claims.map((claim) => (
              <li key={claim.claim_id}>
                {claim.qualified && <span className="mr-1 font-medium text-amber-800">Qualified claim.</span>}
                <span className="mr-1 whitespace-pre-wrap break-words">{claim.text}</span>
                {links(claim.evidence_ids)}
              </li>
            ))}
          </ul>
        )}
        {answer.limitations.length > 0 && (
          <details className="mt-3 rounded-lg bg-slate-50 px-3 py-2 text-sm text-slate-700">
            <summary className="cursor-pointer font-medium">Answer limitations ({answer.limitations.length})</summary>
            <ul className="mt-2 list-disc space-y-1 pl-5">
              {answer.limitations.map((item) => <li key={item}>{limitationNames[item] ?? item.replaceAll('_', ' ')}</li>)}
            </ul>
          </details>
        )}
      </article>

      {answer.documents.length > 0 && (
        <section className={panel} aria-labelledby="research-documents">
          <h3 id="research-documents" className="text-base font-semibold text-slate-900">Documents</h3>
          <ul className="mt-2 divide-y divide-slate-100 text-sm text-slate-700">
            {answer.documents.map((item) => (
              <li key={`${item.document_id}-${item.version_id}`} className="py-2">
                <span className="mr-2 break-words font-medium">{item.name}</span>
                {item.version_id !== null && <span className="mr-2 text-xs">Version ID {item.version_id}</span>}
                {links(item.evidence_ids)}
                {item.classifications.map((classification, index) => (
                  <p key={index} className="mt-0.5 text-xs text-slate-600">
                    {[classification.document_type, classification.category].filter(Boolean).join(' · ') || 'Classification unknown'}
                    {classification.status === 'uncertain' && ' · Uncertain'}
                  </p>
                ))}
                {item.inclusion === 'unknown' && <p className="text-xs text-amber-800">Match unconfirmed</p>}
              </li>
            ))}
          </ul>
        </section>
      )}

      {(answer.records.length > 0 || answer.columns.length > 0 && answer.status === 'partial') && (
        <section className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs" aria-labelledby="result-table-title">
          <div className="flex flex-wrap items-baseline justify-between gap-2 px-5 py-4">
            <h3 id="result-table-title" className="text-base font-semibold text-slate-900">Structured results</h3>
            <span className="text-xs text-slate-600">{answer.records.length} records on this {answer.page === 0 ? 'preview' : 'page'}</span>
          </div>
          <div className="overflow-x-auto focus-visible:outline-2 focus-visible:outline-indigo-500"
            tabIndex={0} role="region" aria-label="Scroll structured results">
            <table className="w-full border-collapse text-left text-sm">
              <thead className="border-y border-slate-200 bg-slate-50 text-slate-700">
                <tr>
                  {answer.columns.map((column) => <th key={column} scope="col" className="min-w-36 px-4 py-2.5 font-semibold">{column}</th>)}
                  <th scope="col" className="min-w-28 px-4 py-2.5 font-semibold">Record source</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-slate-800">
                {answer.records.map((record) => {
                  const byField = new Map(record.cells.map((cell) => [cell.field, cell]))
                  return (
                    <tr key={record.record_id} className="align-top">
                      {answer.columns.map((column) => {
                        const cell = byField.get(column)
                        return (
                          <td key={column} className="px-4 py-2.5">
                            {cell?.status !== 'found' && <span className={`block text-xs ${cell?.status === 'conflicting' ? 'font-semibold text-amber-800' : 'text-slate-600'}`}>
                              {cell ? cellNames[cell.status] : 'Not examined'}
                            </span>}
                            {cell?.candidates.map((candidate, index) => (
                              <div key={index} className="my-0.5 break-words">
                                <span className="mr-1.5 whitespace-pre-wrap tabular-nums">{candidate.raw}</span>
                                {candidate.normalized && valueText(candidate.normalized) !== candidate.raw && (
                                  <span className="mr-1.5 text-xs tabular-nums text-slate-600">({valueText(candidate.normalized)})</span>
                                )}
                                {links(candidate.evidence_ids)}
                              </div>
                            ))}
                          </td>
                        )
                      })}
                      <td className="px-4 py-2.5">
                        {links(record.evidence_ids)}
                        {record.identity === 'ambiguous' && <p className="text-xs text-amber-800">Uncertain record identity</p>}
                        {record.inclusion !== 'included' && (
                          <p className="text-xs text-slate-600">{record.inclusion === 'excluded' ? 'Excluded from calculation' : 'Inclusion uncertain'}</p>
                        )}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {answer.calculations.length > 0 && (
        <section className={panel} aria-labelledby="research-calculations">
          <h3 id="research-calculations" className="text-base font-semibold text-slate-900">Calculations</h3>
          <ul className="mt-3 grid gap-3 sm:grid-cols-2">
            {answer.calculations.map((item) => (
              <li key={item.calculation_id} className="min-w-0 space-y-1.5 rounded-lg border border-slate-200 px-3 py-2.5">
                <h4 className="text-sm font-semibold text-slate-800">{item.result.label}</h4>
                {item.result.group.length > 0 && <p className="text-xs text-slate-600">{item.result.group.map(valueText).join(' · ')}</p>}
                <p className="break-words text-lg font-semibold tabular-nums text-slate-900">
                  {item.result.value ? valueText(item.result.value) :
                    item.result.label === 'side_by_side' && item.qualifier === 'final' ? 'See the compared records' : 'Value undetermined'}
                </p>
                <p className="text-xs font-medium text-slate-700">
                  {{ final: 'Final', known_subtotal: 'Known subtotal', incomplete: 'Incomplete' }[item.qualifier]}
                  {item.result.reason && ` · ${item.result.reason}`}
                </p>
                <p className="text-xs leading-relaxed text-slate-600">
                  {item.result.examined} examined · {item.result.included} included · {item.result.excluded} excluded
                  {' · '}{item.result.missing} missing · {item.result.incompatible} incompatible
                </p>
                {item.result.documents_remaining !== null && item.result.documents_remaining > 0 && (
                  <p className="text-xs text-slate-600">{item.result.documents_remaining} documents remaining</p>
                )}
                <div>{links(item.evidence_ids)}</div>
                {item.supporting_evidence_truncated && <p className="text-xs text-slate-600">Additional supporting sources omitted.</p>}
              </li>
            ))}
          </ul>
        </section>
      )}

      {pageControls && (
        <nav aria-label="Result pagination" className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-white p-3">
          <button type="button" className={button} disabled={busy || answer.page <= 1}
            onClick={() => selectPage(answer.page - 1)}><ChevronLeft size={16} aria-hidden /> Previous page</button>
          <p className="text-sm tabular-nums text-slate-700">Result page {answer.page}</p>
          <button type="button" className={button} disabled={busy || !hasNextPage}
            onClick={() => nextCached ? selectPage(answer.page + 1) : nextPage()}>
            Next page <ChevronRight size={16} aria-hidden />
          </button>
        </nav>
      )}
      {answer.coverage && <Coverage coverage={answer.coverage} />}
      {answer.citations.length > 0 ? (
        <Sources key={answer.page} citations={answer.citations} runId={run.run_id} page={answer.page} />
      ) : answer.status === 'complete' && (
        <p className="flex items-center gap-2 text-xs text-slate-600">
          <FileText size={16} aria-hidden /> No source excerpts were included on this result page.
        </p>
      )}
    </section>
  )
}
