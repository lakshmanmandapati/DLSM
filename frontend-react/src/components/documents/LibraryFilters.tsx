import { Search, X } from 'lucide-react'
import type { DocumentFileType, DocumentStatus } from '../../types/document'

export type SortOption = 'newest' | 'oldest' | 'name_asc' | 'name_desc'
export type TypeFilterValue = 'ALL' | DocumentFileType
export type StatusFilterValue = 'ALL' | DocumentStatus

interface LibraryFiltersProps {
  searchQuery: string
  onSearchChange: (value: string) => void
  fileTypeFilter: TypeFilterValue
  onFileTypeChange: (value: TypeFilterValue) => void
  statusFilter: StatusFilterValue
  onStatusChange: (value: StatusFilterValue) => void
  sortBy: SortOption
  onSortChange: (value: SortOption) => void
  totalCount: number
  matchingCount: number
  hasActiveFilters: boolean
  onClearFilters: () => void
}

export function LibraryFilters({
  searchQuery,
  onSearchChange,
  fileTypeFilter,
  onFileTypeChange,
  statusFilter,
  onStatusChange,
  sortBy,
  onSortChange,
  totalCount,
  matchingCount,
  hasActiveFilters,
  onClearFilters,
}: LibraryFiltersProps) {
  return (
    <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-4 shadow-xs sm:p-5">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-12">
        {/* Search */}
        <div className="sm:col-span-2 lg:col-span-5">
          <label htmlFor="library-search" className="sr-only">
            Search documents by filename
          </label>
          <div className="relative">
            <Search className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              id="library-search"
              type="text"
              value={searchQuery}
              onChange={(event) => onSearchChange(event.target.value)}
              placeholder="Search by filename..."
              className="block w-full rounded-lg border border-slate-300 bg-white py-2 pr-9 pl-9 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none"
            />
            {searchQuery.length > 0 && (
              <button
                type="button"
                onClick={() => onSearchChange('')}
                aria-label="Clear search"
                className="absolute top-1/2 right-2.5 -translate-y-1/2 rounded p-1 text-slate-400 transition hover:bg-slate-100 hover:text-slate-600"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>

        {/* File type filter */}
        <div className="lg:col-span-2">
          <label htmlFor="library-type-filter" className="sr-only">
            Filter by document type
          </label>
          <select
            id="library-type-filter"
            aria-label="Filter by document type"
            value={fileTypeFilter}
            onChange={(event) =>
              onFileTypeChange(event.target.value as TypeFilterValue)
            }
            className="block w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-700 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none"
          >
            <option value="ALL">All Types</option>
            <option value="PDF">PDF</option>
            <option value="TXT">TXT</option>
            <option value="CSV">CSV</option>
            <option value="MD">MD</option>
          </select>
        </div>

        {/* Document status filter */}
        <div className="lg:col-span-2">
          <label htmlFor="library-status-filter" className="sr-only">
            Filter by document status
          </label>
          <select
            id="library-status-filter"
            aria-label="Filter by document status"
            value={statusFilter}
            onChange={(event) =>
              onStatusChange(event.target.value as StatusFilterValue)
            }
            className="block w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-700 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none"
          >
            <option value="ALL">All Statuses</option>
            <option value="available">Available</option>
            <option value="archived">Archived</option>
            <option value="processing">Processing</option>
          </select>
        </div>

        {/* Sort */}
        <div className="sm:col-span-2 lg:col-span-3">
          <label htmlFor="library-sort" className="sr-only">
            Sort documents
          </label>
          <select
            id="library-sort"
            aria-label="Sort documents"
            value={sortBy}
            onChange={(event) => onSortChange(event.target.value as SortOption)}
            className="block w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-700 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 focus:outline-none"
          >
            <option value="newest">Newest First</option>
            <option value="oldest">Oldest First</option>
            <option value="name_asc">Filename A–Z</option>
            <option value="name_desc">Filename Z–A</option>
          </select>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3 text-xs text-slate-500">
        <p>
          {hasActiveFilters
            ? `Showing ${matchingCount} of ${totalCount} ${totalCount === 1 ? 'document' : 'documents'}`
            : `Showing all ${totalCount} ${totalCount === 1 ? 'document' : 'documents'}`}
        </p>
        {hasActiveFilters && (
          <button
            type="button"
            onClick={onClearFilters}
            className="font-medium text-indigo-600 transition hover:text-indigo-700"
          >
            Clear search and filters
          </button>
        )}
      </div>
    </div>
  )
}
