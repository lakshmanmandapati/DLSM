import type { DocumentSummary } from '../types/document'

export function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) {
    return '—'
  }
  if (bytes < 1024) {
    return `${bytes} B`
  }
  const units = ['KB', 'MB', 'GB']
  let size = bytes / 1024
  let unitIndex = 0
  while (size >= 1024 && unitIndex < units.length - 1) {
    size /= 1024
    unitIndex += 1
  }
  return `${size.toFixed(size >= 10 ? 0 : 1)} ${units[unitIndex]}`
}

export function formatDateTime(isoTimestamp: string | null | undefined): string {
  if (!isoTimestamp) {
    return 'Unavailable'
  }
  const parsed = new Date(isoTimestamp)
  if (Number.isNaN(parsed.getTime())) {
    return 'Unavailable'
  }
  return new Intl.DateTimeFormat(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  }).format(parsed)
}

export function parseTimestamp(value: string | null | undefined): number | null {
  if (!value) {
    return null
  }
  const timestamp = Date.parse(value)
  return Number.isNaN(timestamp) ? null : timestamp
}

export function compareDocumentsByDate(
  a: DocumentSummary,
  b: DocumentSummary,
  direction: 'asc' | 'desc',
): number {
  const timeA = parseTimestamp(a.imported_at)
  const timeB = parseTimestamp(b.imported_at)

  if (timeA !== null && timeB !== null && timeA !== timeB) {
    return direction === 'desc' ? timeB - timeA : timeA - timeB
  }
  if (timeA !== null && timeB === null) {
    return -1
  }
  if (timeA === null && timeB !== null) {
    return 1
  }
  return direction === 'desc' ? b.id - a.id : a.id - b.id
}

export function compareDocumentsByName(
  a: DocumentSummary,
  b: DocumentSummary,
  direction: 'asc' | 'desc',
): number {
  const nameComparison = a.name.localeCompare(b.name, undefined, {
    sensitivity: 'base',
    numeric: true,
  })
  if (nameComparison !== 0) {
    return direction === 'asc' ? nameComparison : -nameComparison
  }
  return a.id - b.id
}
