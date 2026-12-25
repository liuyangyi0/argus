import { defineComponent, nextTick, ref } from 'vue'
import { mount } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useCanvasCompositor } from '../useCanvasCompositor'
import type { useHeatmapCache } from '../useHeatmapCache'

type VideoFrameCb = (now: DOMHighResTimeStamp, meta: { mediaTime: number }) => void

function makeMockCtx() {
  return {
    save: vi.fn(),
    restore: vi.fn(),
    scale: vi.fn(),
    setTransform: vi.fn(),
    clearRect: vi.fn(),
    fillRect: vi.fn(),
    drawImage: vi.fn(),
    beginPath: vi.fn(),
    moveTo: vi.fn(),
    lineTo: vi.fn(),
    stroke: vi.fn(),
    strokeRect: vi.fn(),
    arc: vi.fn(),
    fill: vi.fn(),
    fillText: vi.fn(),
    measureText: vi.fn(() => ({ width: 40 })),
    setLineDash: vi.fn(),
    globalAlpha: 1,
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    font: '',
  } as unknown as CanvasRenderingContext2D
}

function makeHeatmapCache(): ReturnType<typeof useHeatmapCache> {
  return {
    get: vi.fn(() => null),
    prefetch: vi.fn(),
    dispose: vi.fn(),
    clear: vi.fn(),
    cacheSize: ref(0),
    stats: () => ({ hits: 0, misses: 0, cached: 0 }),
  } as unknown as ReturnType<typeof useHeatmapCache>
}

describe('useCanvasCompositor RVFC lifecycle', () => {
  const originalProto = Object.getOwnPropertyDescriptor(
    HTMLVideoElement.prototype,
    'requestVideoFrameCallback',
  )
  const originalCancelProto = Object.getOwnPropertyDescriptor(
    HTMLVideoElement.prototype,
    'cancelVideoFrameCallback',
  )

  beforeEach(() => {
    Object.defineProperty(HTMLVideoElement.prototype, 'requestVideoFrameCallback', {
      configurable: true,
      writable: true,
      value: vi.fn(),
    })
    Object.defineProperty(HTMLVideoElement.prototype, 'cancelVideoFrameCallback', {
      configurable: true,
      writable: true,
      value: vi.fn(),
    })
  })

  afterEach(() => {
    if (originalProto) {
      Object.defineProperty(HTMLVideoElement.prototype, 'requestVideoFrameCallback', originalProto)
    } else {
      delete (HTMLVideoElement.prototype as unknown as Record<string, unknown>).requestVideoFrameCallback
    }
    if (originalCancelProto) {
      Object.defineProperty(HTMLVideoElement.prototype, 'cancelVideoFrameCallback', originalCancelProto)
    } else {
      delete (HTMLVideoElement.prototype as unknown as Record<string, unknown>).cancelVideoFrameCallback
    }
  })

  it('cancels prior RVFC handle before re-registering when playback starts and cancels cleanly on stop', async () => {
    let nextId = 1
    const pending = new Map<number, VideoFrameCb>()
    const requestCb = vi.fn((cb: VideoFrameCb) => {
      const id = nextId++
      pending.set(id, cb)
      return id
    })
    const cancelCb = vi.fn((id: number) => {
      pending.delete(id)
    })

    const videoEl = document.createElement('video') as HTMLVideoElement & {
      requestVideoFrameCallback: (cb: VideoFrameCb) => number
      cancelVideoFrameCallback: (id: number) => void
    }
    Object.defineProperty(videoEl, 'readyState', { value: 4, configurable: true })
    Object.defineProperty(videoEl, 'videoWidth', { value: 640, configurable: true })
    Object.defineProperty(videoEl, 'videoHeight', { value: 360, configurable: true })
    videoEl.requestVideoFrameCallback = requestCb
    videoEl.cancelVideoFrameCallback = cancelCb

    const canvasEl = document.createElement('canvas')
    vi.spyOn(canvasEl, 'getContext').mockReturnValue(makeMockCtx())

    let api!: ReturnType<typeof useCanvasCompositor>
    const Harness = defineComponent({
      setup() {
        api = useCanvasCompositor({
          canvas: ref(canvasEl),
          videoEl: ref(videoEl),
          fps: ref(10),
          frameCount: ref(50),
          heatmapCache: makeHeatmapCache(),
          signals: ref(null),
          showHeatmap: ref(false),
          showBoxes: ref(false),
          showTrajectory: ref(false),
          showHud: ref(false),
          heatmapOpacity: ref(0.5),
          metadata: ref(null),
        })
        return () => null
      },
    })

    const wrapper = mount(Harness)
    api.updateCanvasSize(640, 360)

    // ReplayCanvas calls start() on canplay (while playing=false), then sets playing=true on play.
    api.start()
    expect(requestCb).toHaveBeenCalledTimes(1)
    expect(pending.size).toBe(1)

    api.playing.value = true
    await nextTick()

    // Old handle #1 must be cancelled before handle #2 is registered (no duplicate chains).
    expect(cancelCb).toHaveBeenCalledWith(1)
    expect(requestCb).toHaveBeenCalledTimes(2)
    expect(pending.size).toBe(1)

    // Delivering frame 1 while playing=true schedules frame 2 (#3).
    const activeCb = pending.get(2)!
    pending.delete(2)
    activeCb(16, { mediaTime: 0.2 })
    expect(api.currentIndex.value).toBe(2)
    expect(pending.size).toBe(1)
    expect(pending.has(3)).toBe(true)

    // stop() cancels the sole active RVFC handle.
    api.stop()
    expect(cancelCb).toHaveBeenCalledWith(3)
    expect(pending.size).toBe(0)

    wrapper.unmount()
  })
})
