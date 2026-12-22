import { useEffect, useState } from 'react'
import type { LiveAccessMode } from './types'

/** Обновляем подсказки, даже если Джарвис открыт все 30 дней. Срок проверяет и сам ПК. */
export function useLiveAccess(mode: LiveAccessMode, until: number): LiveAccessMode {
  const [expired, setExpired] = useState(0)
  useEffect(() => {
    if (mode !== 'month') return
    let timer: number
    const check = () => {
      window.clearTimeout(timer)
      const left = until * 1000 - Date.now()
      // 30 дней превышают максимальный интервал одного таймера WebView.
      if (left > 0) timer = window.setTimeout(check, Math.min(left, 3_600_000))
      else setExpired(until)
    }
    check()
    window.addEventListener('focus', check)
    return () => {
      window.clearTimeout(timer)
      window.removeEventListener('focus', check)
    }
  }, [mode, until])
  return mode === 'month' && expired === until ? 'ask' : mode
}
