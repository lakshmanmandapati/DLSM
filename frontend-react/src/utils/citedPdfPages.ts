import type { Citation, ChatMessage } from '../types/chat'
import type { DocumentRecord } from '../types/document'

export interface CitedPdfPage {
  pageNumber: number
  citations: Citation[]
}

export interface CitedPdfDocument {
  id: string
  filename: string
  pages: CitedPdfPage[]
}

export function referencedPageCitations(answer: ChatMessage | undefined): Citation[] {
  if (!answer) return []
  const numbers = new Set<number>()
  // Use the same citation markers and fenced-code exclusion as the backend.
  const content = answer.content.replace(/```[\s\S]*?(?:```|$)/g, '')
  for (const match of content.matchAll(/\[(\d+(?:\s*,\s*\d+)*)\]|【(\d+(?:\s*,\s*\d+)*)】/g)) {
    for (const number of (match[1] ?? match[2]).split(',')) numbers.add(Number(number))
  }
  return answer.citations.filter((citation) => numbers.has(citation.number) &&
    citation.page_number != null && Number.isInteger(citation.page_number) && citation.page_number > 0)
}

export function groupCitedPdfPages(citations: Citation[], documents: DocumentRecord[] | undefined): CitedPdfDocument[] {
  const pdfs = new Map(documents?.filter((document) => document.file_type.toLowerCase() === 'pdf')
    .map((document) => [document.id, document]))
  const groups = new Map<string, CitedPdfDocument>()
  for (const citation of citations) {
    const original = pdfs.get(citation.document_id)
    if (!original || citation.page_number == null) continue
    let group = groups.get(original.id)
    if (!group) {
      group = { id: original.id, filename: original.filename, pages: [] }
      groups.set(original.id, group)
    }
    const page = group.pages.find((item) => item.pageNumber === citation.page_number)
    if (page) page.citations.push(citation)
    else group.pages.push({ pageNumber: citation.page_number, citations: [citation] })
  }
  return [...groups.values()]
}
