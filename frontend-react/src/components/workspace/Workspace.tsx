import type { ReactNode } from 'react'
import { AlertCircle, Loader2 } from 'lucide-react'
import type { Repository } from '../../types/document'

export function PageHeading({ title, description, actions }: { title: string; description?: string; actions?: ReactNode }) {
  return <header className="workspace-heading">
    <div><h1>{title}</h1>{description && <p>{description}</p>}</div>
    {actions && <div className="workspace-actions">{actions}</div>}
  </header>
}

export function Problem({ children, retry }: { children?: ReactNode; retry?: () => void }) {
  if (!children) return null
  return <div className="workspace-problem" role="alert">
    <AlertCircle size={17} aria-hidden />
    <span>{children}</span>
    {retry && <button type="button" className="ws-button" onClick={retry}>Retry</button>}
  </div>
}

export function Loading({ children }: { children: ReactNode }) {
  return <p className="workspace-muted flex items-center gap-2 py-3" role="status">
    <Loader2 size={16} className="animate-spin" aria-hidden />{children}
  </p>
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="workspace-empty">{children}</div>
}

export function RepositorySelect({ repositories, value, onChange, disabled, optional }: {
  repositories: Repository[]
  value: string
  onChange: (value: string) => void
  disabled?: boolean
  optional?: boolean
}) {
  return <label className="ws-field">Repository
    <select value={value} onChange={(event) => onChange(event.target.value)} disabled={disabled} required={!optional}>
      <option value="">{optional ? 'All repositories' : 'Select a repository'}</option>
      {repositories.map((repository) => <option key={repository.id} value={repository.id}>{repository.name}</option>)}
    </select>
  </label>
}
