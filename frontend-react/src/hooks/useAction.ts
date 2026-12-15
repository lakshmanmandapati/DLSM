import { useRef, useState } from 'react'
import { errorMessage } from '../api/client'

export function useAction() {
  const lock = useRef(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function run(action: () => Promise<void>) {
    if (lock.current) return
    lock.current = true
    setError('')
    setBusy(true)
    try {
      await action()
    } catch (problem) {
      setError(errorMessage(problem))
    } finally {
      lock.current = false
      setBusy(false)
    }
  }

  return { run, busy, error }
}
