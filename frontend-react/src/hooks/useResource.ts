import { useEffect, useEffectEvent, useState } from 'react'
import { errorMessage } from '../api/client'

interface Result<T> {
  key: string
  data?: T
  error?: string
}

export function useResource<T>(
  key: string | null,
  load: (signal: AbortSignal) => Promise<T>,
  poll?: (data: T) => boolean,
) {
  const request = useEffectEvent(load)
  const shouldPoll = useEffectEvent((data: T) => poll?.(data) ?? false)
  const [result, setResult] = useState<Result<T>>()
  const [revision, setRevision] = useState(0)

  useEffect(() => {
    if (key === null) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined

    async function update(currentKey: string) {
      try {
        const data = await request(controller.signal)
        if (controller.signal.aborted) return
        setResult({ key: currentKey, data })
        if (shouldPoll(data)) timer = setTimeout(() => void update(currentKey), 2500)
      } catch (error) {
        if (!controller.signal.aborted) {
          setResult((previous) => ({
            key: currentKey,
            data: previous?.key === currentKey ? previous.data : undefined,
            error: errorMessage(error),
          }))
        }
      }
    }

    queueMicrotask(() => { if (!controller.signal.aborted) void update(key) })
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [key, revision])

  const current = result?.key === key ? result : undefined
  return {
    data: current?.data,
    error: current?.error,
    loading: key !== null && !current,
    reload: () => setRevision((value) => value + 1),
    replace: (data: T) => { if (key !== null) setResult({ key, data }) },
  }
}
