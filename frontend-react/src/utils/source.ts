export function sourceHref(document: string, chunk: string, page?: number | null) {
  const query = new URLSearchParams({ chunk })
  if (page != null) query.set('page', String(page))
  return `/documents/${document}?${query}`
}
