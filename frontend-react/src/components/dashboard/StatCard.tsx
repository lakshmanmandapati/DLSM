import type { LucideIcon } from 'lucide-react'

interface StatCardProps {
  label: string
  value: number | null
  helper: string
  icon: LucideIcon
  isLoading: boolean
  accentClassName?: string
}

export function StatCard({
  label,
  value,
  helper,
  icon: Icon,
  isLoading,
  accentClassName = 'bg-indigo-50 text-indigo-600',
}: StatCardProps) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
      <div className="flex items-center justify-between">
        <p className="text-sm font-medium text-slate-600">{label}</p>
        <span
          className={`flex h-9 w-9 items-center justify-center rounded-lg ${accentClassName}`}
        >
          <Icon className="h-4 w-4" />
        </span>
      </div>

      {isLoading ? (
        <div
          aria-label={`Loading ${label}`}
          className="mt-3 h-8 w-16 animate-pulse rounded-md bg-slate-200"
        />
      ) : (
        <p className="mt-3 text-2xl font-semibold tracking-tight text-slate-900">
          {value ?? '—'}
        </p>
      )}

      <p className="mt-1 text-xs text-slate-500">{helper}</p>
    </div>
  )
}
