import { afterEach, describe, expect, it, vi } from 'vitest'
import { randomUUID } from '../uuid'

const UUID_V4_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i

describe('randomUUID', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('uses native crypto.randomUUID when available in Secure Contexts', () => {
    const nativeUuid = vi.fn(() => '11111111-2222-4333-8444-555555555555')
    vi.stubGlobal('crypto', {
      randomUUID: nativeUuid,
      getRandomValues: vi.fn(),
    })

    expect(randomUUID()).toBe('11111111-2222-4333-8444-555555555555')
    expect(nativeUuid).toHaveBeenCalledTimes(1)
  })

  it('falls back to RFC 4122 v4 via crypto.getRandomValues on LAN HTTP origins', () => {
    const getRandomValues = vi.fn((arr: Uint8Array) => {
      for (let i = 0; i < arr.length; i += 1) {
        arr[i] = (i * 17 + 3) & 0xff
      }
      return arr
    })
    vi.stubGlobal('crypto', {
      randomUUID: undefined,
      getRandomValues,
    })

    const value = randomUUID()
    expect(getRandomValues).toHaveBeenCalledTimes(1)
    expect(value).toMatch(UUID_V4_RE)
  })
})
