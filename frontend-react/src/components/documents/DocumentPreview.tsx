import { AlertCircle, FileText, Info } from 'lucide-react'
import type { ReactNode } from 'react'
import type { DocumentDetail, DocumentFileType } from '../../types/document'

interface DocumentPreviewProps {
  document: DocumentDetail
}

const PREVIEW_SUBTITLES: Record<DocumentFileType, string> = {
  TXT: 'Bounded UTF-8 plain text preview',
  CSV: 'Bounded CSV plain-text preview',
  MD: 'Bounded Markdown preview',
  PDF: 'Bounded selectable PDF text preview',
}

function renderInlineMarkdown(text: string, keyPrefix: string): ReactNode[] {
  const tokens = text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g)
  return tokens.map((token, index) => {
    const key = `${keyPrefix}-${index}`
    if (token.startsWith('`') && token.endsWith('`') && token.length >= 2) {
      return (
        <code
          key={key}
          className="rounded bg-slate-200/70 px-1 py-0.5 font-mono text-[0.85em] text-slate-900"
        >
          {token.slice(1, -1)}
        </code>
      )
    }
    if (token.startsWith('**') && token.endsWith('**') && token.length >= 4) {
      return (
        <strong key={key} className="font-semibold text-slate-900">
          {token.slice(2, -2)}
        </strong>
      )
    }
    return token
  })
}

function SafeMarkdownPreview({ content }: { content: string }) {
  const lines = content.split(/\r?\n/)
  const blocks: ReactNode[] = []
  let index = 0

  while (index < lines.length) {
    const line = lines[index]
    const trimmed = line.trim()

    if (!trimmed) {
      index += 1
      continue
    }

    if (trimmed.startsWith('```')) {
      const codeLines: string[] = []
      index += 1
      while (index < lines.length && !lines[index].trim().startsWith('```')) {
        codeLines.push(lines[index])
        index += 1
      }
      if (index < lines.length) {
        index += 1
      }
      blocks.push(
        <pre
          key={`code-${index}`}
          className="overflow-x-auto rounded-lg bg-slate-900 p-3 font-mono text-xs text-slate-100"
        >
          {codeLines.join('\n')}
        </pre>,
      )
      continue
    }

    const headingMatch = /^(#{1,6})\s+(.*)$/.exec(trimmed)
    if (headingMatch) {
      const level = headingMatch[1].length
      const headingText = headingMatch[2]
      const sizeClass =
        level === 1
          ? 'text-lg font-semibold text-slate-900'
          : level === 2
            ? 'text-base font-semibold text-slate-900'
            : 'text-sm font-semibold text-slate-800'
      blocks.push(
        <p key={`h-${index}`} className={sizeClass}>
          {renderInlineMarkdown(headingText, `h-${index}`)}
        </p>,
      )
      index += 1
      continue
    }

    if (/^[-*]\s+/.test(trimmed)) {
      const items: string[] = []
      const startIndex = index
      while (index < lines.length && /^[-*]\s+/.test(lines[index].trim())) {
        items.push(lines[index].trim().replace(/^[-*]\s+/, ''))
        index += 1
      }
      blocks.push(
        <ul
          key={`ul-${startIndex}`}
          className="list-disc space-y-1 pl-5 text-sm text-slate-700"
        >
          {items.map((item, itemIdx) => (
            <li key={`ul-${startIndex}-${itemIdx}`}>
              {renderInlineMarkdown(item, `ul-${startIndex}-${itemIdx}`)}
            </li>
          ))}
        </ul>,
      )
      continue
    }

    if (/^\d+\.\s+/.test(trimmed)) {
      const items: string[] = []
      const startIndex = index
      while (index < lines.length && /^\d+\.\s+/.test(lines[index].trim())) {
        items.push(lines[index].trim().replace(/^\d+\.\s+/, ''))
        index += 1
      }
      blocks.push(
        <ol
          key={`ol-${startIndex}`}
          className="list-decimal space-y-1 pl-5 text-sm text-slate-700"
        >
          {items.map((item, itemIdx) => (
            <li key={`ol-${startIndex}-${itemIdx}`}>
              {renderInlineMarkdown(item, `ol-${startIndex}-${itemIdx}`)}
            </li>
          ))}
        </ol>,
      )
      continue
    }

    blocks.push(
      <p key={`p-${index}`} className="text-sm leading-relaxed text-slate-700">
        {renderInlineMarkdown(line, `p-${index}`)}
      </p>,
    )
    index += 1
  }

  return <div className="space-y-3">{blocks}</div>
}

export function DocumentPreview({ document }: DocumentPreviewProps) {
  return (
    <section
      aria-label="Content preview"
      className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs sm:p-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Content Preview
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            {PREVIEW_SUBTITLES[document.file_type]}
          </p>
        </div>

        {document.preview_truncated && (
          <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-1 text-xs font-medium text-amber-800 ring-1 ring-amber-600/20">
            <Info className="h-3.5 w-3.5" />
            <span>Truncated preview</span>
          </span>
        )}
      </div>

      <div className="mt-4">
        {document.preview !== null ? (
          <div className="space-y-3">
            {document.file_type === 'MD' ? (
              <div className="max-h-[32rem] overflow-y-auto rounded-lg border border-slate-200 bg-slate-50/70 p-4">
                <SafeMarkdownPreview content={document.preview} />
              </div>
            ) : (
              <pre className="max-h-[32rem] overflow-auto whitespace-pre-wrap break-words rounded-lg border border-slate-200 bg-slate-50 p-4 font-mono text-xs leading-relaxed text-slate-800 sm:text-sm">
                {document.preview}
              </pre>
            )}

            {document.preview_truncated && (
              <p className="text-xs text-slate-500">
                Preview truncated to the first 1,000 characters returned by the API.
              </p>
            )}
          </div>
        ) : (
          <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50/70 px-5 py-10 text-center">
            {document.file_type === 'PDF' ? (
              <AlertCircle className="mx-auto h-8 w-8 text-amber-500" />
            ) : (
              <FileText className="mx-auto h-8 w-8 text-slate-400" />
            )}
            <p className="mt-3 text-sm font-medium text-slate-800">
              Preview unavailable
            </p>
            <p className="mt-1 text-sm text-slate-600">
              {document.preview_message ??
                'No previewable text is available for this document.'}
            </p>
          </div>
        )}
      </div>
    </section>
  )
}
