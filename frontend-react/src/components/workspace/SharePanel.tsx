import { useState } from 'react'
import { Copy, ExternalLink } from 'lucide-react'
import { createShare, listShares, revokeShare, shareLabels, type ShareKind, type ShareLink } from '../../api/shares'
import type { Authorization } from '../../api/client'
import { useAction } from '../../hooks/useAction'
import { useResource } from '../../hooks/useResource'
import { formatDateTime } from '../../utils/documentFormat'
import { Empty, Loading, Problem } from './Workspace'

type ShareTarget = { auth: Authorization; kind: ShareKind; id: string }

export function SharePanel({ auth, kind, id, label }: ShareTarget & { label: string }) {
  const [open, setOpen] = useState(false)
  return <details className="ws-details min-w-0" onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary>{label}</summary>
    <div className="mt-3"><ShareControls auth={auth} kind={kind} id={id} active={open} /></div>
  </details>
}

export function ShareControls({ auth, kind, id, active }: ShareTarget & { active: boolean }) {
  const action = useAction()
  const [created, setCreated] = useState<{ id: string; url: string }>()
  const [copied, setCopied] = useState(false)
  const links = useResource(active ? `${kind}:${id}` : null, (signal) => listShares(auth, { kind, target_id: id }, signal))
  if (!active) return null

  return <div className="workspace-stack">
    <form className="workspace-stack" onSubmit={(event) => {
      event.preventDefault()
      const value = String(new FormData(event.currentTarget).get('days')).trim()
      void action.run(async () => {
        const link = await createShare(auth, kind, id, value ? Number(value) : null)
        setCreated({ id: link.id, url: new URL(link.path, window.location.origin).href })
        setCopied(false)
        links.reload()
      })
    }}>
      <p className="workspace-muted text-sm">Anyone with the link can read this {shareLabels[kind].toLowerCase()}.</p>
      <label className="ws-field">Expires after (days)<input type="number" name="days" min="1" max="365" placeholder="Leave blank for no expiry" /></label>
      <button className="ws-button" disabled={action.busy}>Create public link</button>
    </form>
    <Problem>{action.error}</Problem>
    {created && <div className="workspace-stack">
      <label className="ws-field">Public URL
        <input readOnly value={created.url} onFocus={(event) => event.currentTarget.select()} />
      </label>
      <div className="workspace-actions">
        <button type="button" className="ws-button" disabled={action.busy} onClick={() =>
          void action.run(async () => { await navigator.clipboard.writeText(created.url); setCopied(true) })}>
          <Copy size={14} />{copied ? 'Copied' : 'Copy link'}
        </button>
        <a className="ws-button" href={created.url} target="_blank" rel="noreferrer"><ExternalLink size={14} /> Open public view</a>
      </div>
      <p className="workspace-muted text-xs">Copy the full URL now. Saved links display only their prefix.</p>
    </div>}
    <Problem retry={links.reload}>{links.error}</Problem>
    {links.loading && <Loading>Loading share links…</Loading>}
    {links.data && <ShareList auth={auth} links={links.data} onChange={(id) => {
      if (created?.id === id) setCreated(undefined)
      links.reload()
    }} />}
  </div>
}

export function ShareList({ auth, links, onChange }: { auth: Authorization; links: ShareLink[]; onChange: (id: string) => void }) {
  const action = useAction()
  return links.length === 0 ? <Empty>No share links yet.</Empty> : <>
    <Problem>{action.error}</Problem>
    <ul aria-label="Share links">
      {links.map((link) => <li className="ws-row" key={link.id}>
        <div>
          <p className="font-semibold">{shareLabels[link.kind]} <code className="text-xs">{link.token_prefix}…</code></p>
          <p className="workspace-muted text-xs">{link.view_count} views · {link.expires_at ? `Expires ${formatDateTime(link.expires_at)}` : 'No expiry'}</p>
          {link.last_viewed_at && <p className="workspace-muted text-xs">Last viewed {formatDateTime(link.last_viewed_at)}</p>}
        </div>
        <div className="workspace-actions">
          <span className={`ws-status ws-status-${link.status}`}>{link.status}</span>
          {link.status === 'active' && <button type="button" className="ws-button ws-danger" disabled={action.busy}
            onClick={() => {
              if (window.confirm('Revoke this public link? Anyone using it will lose access.')) {
                void action.run(async () => { await revokeShare(auth, link.id); onChange(link.id) })
              }
            }}>Revoke link</button>}
        </div>
      </li>)}
    </ul>
  </>
}
