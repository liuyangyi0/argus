import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it } from 'vitest'

import { useErrorStore } from '../useErrorStore'

describe('useErrorStore typed unknown narrowing', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
  })

  it('safely ignores non-record payloads and normalizes unknown error objects', () => {
    const store = useErrorStore()
    store.pushError(null)
    store.pushError(undefined)
    store.pushError('raw-string')
    store.pushError([1, 2, 3])
    expect(store.errors).toHaveLength(0)

    store.pushError({
      severity: 'unexpected_level',
      source: 'pipeline',
      code: 503,
      message: 'camera stalled',
      context: { camera_id: 'cam_01' },
    })
    expect(store.errors).toHaveLength(1)
    expect(store.errors[0]).toMatchObject({
      severity: 'error',
      source: 'pipeline',
      code: '503',
      message: 'camera stalled',
      context: { camera_id: 'cam_01' },
    })

    store.pushError({
      severity: 'warning',
      source: 'detector',
      code: 'LOW_LIGHT',
      message: 'dark frame',
      context: ['not-a-record'],
    })
    expect(store.errors[0]).toMatchObject({
      severity: 'warning',
      context: {},
    })
    expect(store.unreadCount).toBe(1)
    expect(store.totalUnread).toBe(2)
  })
})
