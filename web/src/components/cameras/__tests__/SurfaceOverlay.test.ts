import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils'
import { KeepAlive, nextTick, ref } from 'vue'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { api } from '../../../api/client'
import type { CameraSurfaces } from '../../../api/surfaces'
import SurfaceOverlay from '../SurfaceOverlay.vue'
import OverviewLiveStream from '../../OverviewLiveStream.vue'
import ZoneEditor from '../../ZoneEditor.vue'

vi.mock('../../../api/client', () => ({
  api: { get: vi.fn() },
  unwrap: (response: { data: { data: CameraSurfaces } }) => response.data.data,
}))

vi.mock('../../../composables/useGo2RTC', () => ({
  useGo2RTC: () => ({
    videoRef: ref(null), mjpegRef: ref(null), status: ref('playing'),
    fallbackReason: ref(null), start: vi.fn(), stop: vi.fn(),
  }),
  streamFallbackReasonLabel: () => '',
}))

enableAutoUnmount(afterEach)
const defaults = { cameraId: 'cam/a', media: null, fit: 'contain' as const }
const get = vi.mocked(api.get)
function response(overrides: Partial<CameraSurfaces> = {}) {
  const data: CameraSurfaces = {
    camera_id: 'cam/a', reference_size: [1920, 1080], state: 'candidate',
    regions: [{ id: 'door', material: 'glass', polygon: [[0, 0], [0.25, 0], [0.25, 0.5]] }],
    ...overrides,
  }
  return { data: { code: 0, msg: 'ok', data } }
}

beforeEach(() => {
  vi.useFakeTimers()
  get.mockReset().mockResolvedValue(response())
})
afterEach(() => { vi.useRealTimers() })

describe('read-only material overlay', () => {
  it('distinguishes outlines retained across a brief obstruction', async () => {
    get.mockResolvedValue(response({
      regions: [{ id: 'prior-1', material: 'glass', carried: true, polygon: [[0, 0], [1, 0], [1, 1]] }],
    }))
    const root = mount(SurfaceOverlay, { props: defaults })
    await flushPromises()
    expect(root.text()).toContain('暂留 1')
    expect(root.get('polygon').classes()).toContain('carried')
  })

  it('keeps a camera-specific API path and maps normalized polygons to a cropped overview', async () => {
    const root = mount(OverviewLiveStream, { props: { cameraId: 'cam/a', online: true } })
    await flushPromises()
    expect(get).toHaveBeenCalledWith('/cameras/cam%2Fa/surfaces', { signal: expect.any(AbortSignal) })
    const svg = root.get('svg')
    expect(svg.attributes('preserveAspectRatio')).toBe('xMidYMid slice')
    expect(svg.attributes('viewBox')).toBe('0 0 1920 1080')
    expect(svg.get('polygon').attributes('points')).toBe('0,0 480,0 480,540')
    expect(root.get('button').attributes('aria-pressed')).toBe('true')
    expect(root.text()).toContain('玻璃 1 · 自动候选')
    expect(root.text()).not.toContain('水面')
    await root.get('button').trigger('click')
    expect(root.find('polygon').exists()).toBe(false)
    expect(root.get('button').attributes('aria-pressed')).toBe('false')
    await root.get('button').trigger('click')
    expect(root.find('polygon').exists()).toBe(true)
    await root.setProps({ online: false })
    expect(root.find('button').exists()).toBe(false)
    expect(get.mock.calls[0][1]?.signal?.aborted).toBe(true)
  })

  it('uses decoded dimensions when manual regions have no reference size', async () => {
    get.mockResolvedValue(response({ state: 'confirmed', reference_size: null }))
    const media = document.createElement('video')
    const root = mount(SurfaceOverlay, { props: { ...defaults, media } })
    await flushPromises()
    expect(root.find('svg').exists()).toBe(false)
    Object.defineProperties(media, {
      videoWidth: { value: 1280 }, videoHeight: { value: 720 },
    })
    media.dispatchEvent(new Event('resize'))
    await nextTick()
    expect(root.get('svg').attributes('preserveAspectRatio')).toBe('xMidYMid meet')
    expect(root.get('svg').attributes('viewBox')).toBe('0 0 1280 720')
    expect(root.get('polygon').attributes('points')).toBe('0,0 320,0 320,360')
    expect(root.get('button').text()).toContain('已确认')
    const image = document.createElement('img')
    await root.setProps({ media: image })
    Object.defineProperties(image, {
      naturalWidth: { value: 640 }, naturalHeight: { value: 480 },
    })
    image.dispatchEvent(new Event('load'))
    await nextTick()
    expect(root.get('svg').attributes('viewBox')).toBe('0 0 640 480')
  })

  it('keeps the snapshot toggle outside the drawing area and never changes zones', async () => {
    const root = mount(ZoneEditor, {
      props: { cameraId: defaults.cameraId, imageSrc: '/snapshot', modelValue: [] },
      global: { stubs: ['a-space', 'a-button', 'a-select', 'a-select-option', 'a-tag'] },
    })
    await flushPromises()
    expect(root.find('.editor-canvas-wrapper button').exists()).toBe(false)
    expect(root.find('.editor-svg polygon').exists()).toBe(false)
    expect(root.find('.surface-overlay polygon').exists()).toBe(true)
    await root.get('.editor-controls .surface-toggle').trigger('click')
    expect(root.find('.surface-overlay polygon').exists()).toBe(false)
    expect(root.emitted('update:modelValue')).toBeUndefined()
  })

  it('does not let an old response replace a switched camera or start another poll', async () => {
    let late!: (value: ReturnType<typeof response>) => void
    get.mockImplementationOnce(() => new Promise(resolve => { late = resolve }))
      .mockResolvedValue(response({
        camera_id: 'other', state: 'confirmed',
        regions: [{ id: 'basin', material: 'water', polygon: [[0, 0], [1, 0], [0, 1]] }],
      }))
    const root = mount(SurfaceOverlay, { props: defaults })
    await root.setProps({ cameraId: 'other' })
    await flushPromises()
    expect(get.mock.calls[0][1]?.signal?.aborted).toBe(true)
    late(response())
    await flushPromises()
    expect(root.text()).toContain('水面 1 · 已确认')
    expect(root.text()).not.toContain('玻璃')
    await vi.advanceTimersByTimeAsync(5000)
    expect(get).toHaveBeenCalledTimes(2)
  })

  it('removes stale information on failure, invalid data or an unrelated camera', async () => {
    get.mockResolvedValueOnce(response())
      .mockRejectedValueOnce(new Error('offline'))
      .mockResolvedValueOnce(response({ camera_id: 'unrelated' }))
      .mockResolvedValueOnce(response({
        regions: [{ id: 'broken', material: 'glass', polygon: [[0, 0], [2, 0], [0, 1]] }],
      }))
    const root = mount(SurfaceOverlay, { props: defaults })
    await flushPromises()
    expect(root.find('polygon').exists()).toBe(true)
    for (const ms of [5000, 30000, 30000]) {
      await vi.advanceTimersByTimeAsync(ms)
      expect(root.find('polygon').exists()).toBe(false)
    }
    expect(get).toHaveBeenCalledTimes(4)
  })

  it('stops on route deactivation and reloads the current state on reactivation', async () => {
    get.mockResolvedValueOnce(response({ state: 'collecting' }))
    const open = ref(true)
    const root = mount({
      components: { KeepAlive, SurfaceOverlay },
      setup() { return { open } },
      template: '<KeepAlive><SurfaceOverlay v-if="open" camera-id="cam/a" fit="cover" :media="null" /></KeepAlive>',
    })
    await flushPromises()
    expect(root.text()).toContain('识别中')
    expect(root.find('polygon').exists()).toBe(false)
    open.value = false
    await nextTick()
    await vi.advanceTimersByTimeAsync(30000)
    expect(get).toHaveBeenCalledTimes(1)
    open.value = true
    await flushPromises()
    expect(root.find('polygon').exists()).toBe(true)
    expect(get).toHaveBeenCalledTimes(2)
  })

  it.each(['unavailable', 'disabled', 'empty'] as const)('shows no regions for %s', async state => {
    get.mockResolvedValue(response({ state }))
    const root = mount(SurfaceOverlay, { props: defaults })
    await flushPromises()
    expect(root.find('polygon').exists()).toBe(false)
    expect(root.find('button').exists()).toBe(false)
  })
})
