import { mount } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { defineComponent, h, KeepAlive, nextTick, ref } from 'vue'

import VideoTile, { type CameraTileData } from '../VideoTile.vue'

const streamStart = vi.hoisted(() => vi.fn())
const streamStop = vi.hoisted(() => vi.fn())
const streamStatus = vi.hoisted(() => ({ value: 'idle' as 'idle' | 'connecting' | 'playing' | 'error' | 'fallback' }))

vi.mock('../../composables/useGo2RTC', async () => {
  const { ref } = await import('vue')
  return {
    useGo2RTC: () => {
      const status = ref(streamStatus.value)
      return {
        videoRef: ref(null),
        mjpegRef: ref(null),
        status,
        fallbackReason: ref(null),
        start: () => {
          status.value = 'playing'
          streamStart()
        },
        stop: () => {
          status.value = 'idle'
          streamStop()
        },
      }
    },
    streamFallbackReasonLabel: () => 'WebRTC 失败',
  }
})

vi.mock('../Sparkline.vue', () => ({ default: { template: '<div />' } }))
vi.mock('../cameras/SurfaceOverlay.vue', () => ({ default: { template: '<div />' } }))
vi.mock('ant-design-vue', () => ({
  Badge: { template: '<span />' },
  Typography: { Text: { template: '<span><slot /></span>' } },
  Tooltip: { template: '<span><slot /></span>' },
}))
vi.mock('@ant-design/icons-vue', () => ({
  WarningOutlined: { template: '<span />' },
  BellOutlined: { template: '<span />' },
  CheckCircleOutlined: { template: '<span />' },
}))

function makeCamera(overrides: Partial<CameraTileData> = {}): CameraTileData {
  return {
    camera_id: 'cam_01',
    name: 'Camera 1',
    status: 'online',
    current_score: 0.1,
    score_sparkline: [],
    alert_count_today: 0,
    active_alert: null,
    degradation: null,
    ...overrides,
  }
}

describe('VideoTile stream lifecycle & KeepAlive budget release', () => {
  let intersectionCallback: ((entries: Array<{ isIntersecting: boolean }>) => void) | null = null

  beforeEach(() => {
    streamStart.mockReset()
    streamStop.mockReset()
    streamStatus.value = 'idle'
    intersectionCallback = null
    class FakeIntersectionObserver {
      constructor(cb: (entries: Array<{ isIntersecting: boolean }>) => void) {
        intersectionCallback = cb
      }
      observe = vi.fn()
      disconnect = vi.fn()
    }
    vi.stubGlobal('IntersectionObserver', FakeIntersectionObserver)
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('distinguishes a busy detector from cumulative drops and hides stale offline counts', async () => {
    const wrapper = mount(VideoTile, { props: { camera: makeCamera(), layout: '2x2' } })
    const badge = () => wrapper.find('[role="note"]')
    expect(badge().exists()).toBe(false)
    await wrapper.setProps({ camera: makeCamera({ backpressured: true, frames_dropped: 0 }) })
    expect(badge().text()).toBe('检测繁忙')
    await wrapper.setProps({ camera: makeCamera({ backpressured: true, frames_dropped: 4 }) })
    expect(badge().text()).toBe('丢帧 4')
    expect(badge().attributes('aria-label')).toContain('当前检测队列已满')
    await wrapper.setProps({ camera: makeCamera({ frames_dropped: 4 }) })
    expect(badge().attributes('aria-label')).toBe('检测累计丢帧 4 帧')
    expect(badge().attributes('tabindex')).toBe('0')
    await wrapper.setProps({ camera: makeCamera({ status: 'offline', frames_dropped: 4 }) })
    expect(badge().exists()).toBe(false)
    wrapper.unmount()
  })

  it('stops active stream on KeepAlive deactivation and restarts only when active and intersecting', async () => {
    const show = ref(true)
    const cam = ref(makeCamera())
    const Host = defineComponent({
      setup() {
        return () => h(KeepAlive, null, {
          default: () => show.value
            ? h(VideoTile, { camera: cam.value, layout: '2x2' })
            : h('div', { 'data-test': 'other-tab' }),
        })
      },
    })

    const wrapper = mount(Host)
    // Not intersecting yet -> must not start
    expect(streamStart).not.toHaveBeenCalled()

    // Tile scrolls into view -> starts
    intersectionCallback?.([{ isIntersecting: true }])
    await nextTick()
    expect(streamStart).toHaveBeenCalledTimes(1)

    // Switch KeepAlive tab away -> onDeactivated must call stop() to release budget slot
    streamStop.mockClear()
    show.value = false
    await nextTick()
    expect(streamStop).toHaveBeenCalledTimes(1)

    // Even if IntersectionObserver fires while deactivated, must NOT start
    intersectionCallback?.([{ isIntersecting: true }])
    await nextTick()
    expect(streamStart).toHaveBeenCalledTimes(1)

    // Return to KeepAlive tab -> onActivated restarts because tile is intersecting + online
    show.value = true
    await nextTick()
    expect(streamStart).toHaveBeenCalledTimes(2)

    // Camera ID prop change -> stops old stream and starts cleanly for new camera
    streamStop.mockClear()
    cam.value = makeCamera({ camera_id: 'cam_02', name: 'Camera 2' })
    await nextTick()
    expect(streamStop).toHaveBeenCalledTimes(1)
    expect(streamStart).toHaveBeenCalledTimes(3)

    wrapper.unmount()
  })
})
