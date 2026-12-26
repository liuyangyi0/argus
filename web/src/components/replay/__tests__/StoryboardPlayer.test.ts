import { mount, flushPromises } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import StoryboardPlayer from '../StoryboardPlayer.vue'

vi.mock('../../../api/replay', () => ({
  getReplayMetadata: vi.fn().mockResolvedValue({
    alert_id: 'a1',
    camera_id: 'cam_01',
    fps: 10,
    frame_count: 100,
    trigger_frame_index: 20,
    trigger_timestamp: 1000,
    status: 'complete',
    video_url: '/api/replay/a1/video',
  }),
  getReplaySignals: vi.fn().mockResolvedValue({
    timestamps: [],
    anomaly_scores: [],
    has_heatmaps: false,
  }),
  getReplayVideoUrl: vi.fn(() => '/api/replay/a1/video'),
}))

type VideoFrameCb = (now: DOMHighResTimeStamp, meta: { mediaTime: number }) => void

describe('StoryboardPlayer RVFC playback sync', () => {
  const originalReq = Object.getOwnPropertyDescriptor(
    HTMLVideoElement.prototype,
    'requestVideoFrameCallback',
  )
  const originalCancel = Object.getOwnPropertyDescriptor(
    HTMLVideoElement.prototype,
    'cancelVideoFrameCallback',
  )
  const originalResizeObserver = globalThis.ResizeObserver

  beforeEach(() => {
    vi.stubGlobal('ResizeObserver', class {
      observe() {}
      disconnect() {}
    })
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
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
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
    } as unknown as CanvasRenderingContext2D)
  })

  afterEach(() => {
    vi.restoreAllMocks()
    vi.stubGlobal('ResizeObserver', originalResizeObserver)
    if (originalReq) {
      Object.defineProperty(HTMLVideoElement.prototype, 'requestVideoFrameCallback', originalReq)
    } else {
      delete (HTMLVideoElement.prototype as unknown as Record<string, unknown>).requestVideoFrameCallback
    }
    if (originalCancel) {
      Object.defineProperty(HTMLVideoElement.prototype, 'cancelVideoFrameCallback', originalCancel)
    } else {
      delete (HTMLVideoElement.prototype as unknown as Record<string, unknown>).cancelVideoFrameCallback
    }
  })

  it('continues rescheduling RVFC frames across playback instead of freezing on frame 1', async () => {
    let nextId = 1
    const callbacks = new Map<number, VideoFrameCb>()
    const requestCb = vi.fn((cb: VideoFrameCb) => {
      const id = nextId++
      callbacks.set(id, cb)
      return id
    })
    const cancelCb = vi.fn((id: number) => {
      callbacks.delete(id)
    })

    const wrapper = mount(StoryboardPlayer, {
      props: {
        camera: {
          alert_id: 'a1',
          camera_id: 'cam_01',
          trigger_timestamp: 1000,
          metadata_url: '/api/replay/a1/metadata',
          video_url: '/api/replay/a1/video',
          signals_url: '/api/replay/a1/signals',
          trigger_offset_s: 0,
        },
        masterTime: 1,
        playing: false,
        speed: 1,
        showHeatmap: false,
        showBoxes: false,
        showTrajectory: false,
        showHud: false,
        heatmapOpacity: 0.5,
      },
    })
    await flushPromises()

    const videoEl = wrapper.get('video').element as HTMLVideoElement & {
      requestVideoFrameCallback: (cb: VideoFrameCb) => number
      cancelVideoFrameCallback: (id: number) => void
    }
    videoEl.requestVideoFrameCallback = requestCb
    videoEl.cancelVideoFrameCallback = cancelCb
    Object.defineProperty(videoEl, 'duration', { value: 10, configurable: true })
    Object.defineProperty(videoEl, 'readyState', { value: 4, configurable: true })
    Object.defineProperty(videoEl, 'videoWidth', { value: 640, configurable: true })
    Object.defineProperty(videoEl, 'videoHeight', { value: 360, configurable: true })
    let paused = true
    Object.defineProperty(videoEl, 'paused', { get: () => paused, configurable: true })
    videoEl.play = vi.fn(async () => {
      paused = false
      videoEl.dispatchEvent(new Event('play'))
    })
    videoEl.pause = vi.fn(() => {
      paused = true
      videoEl.dispatchEvent(new Event('pause'))
    })

    await wrapper.get('video').trigger('loadedmetadata')
    await wrapper.setProps({ playing: true })
    await flushPromises()

    // Trigger frame 1 -> must reschedule frame 2 because compositor.playing is true.
    expect(callbacks.size).toBe(1)
    const [id1, cb1] = Array.from(callbacks.entries())[0]!
    callbacks.delete(id1)
    cb1(16, { mediaTime: 1.1 })
    expect(callbacks.size).toBe(1)

    // Trigger frame 2 -> must reschedule frame 3.
    const [id2, cb2] = Array.from(callbacks.entries())[0]!
    callbacks.delete(id2)
    cb2(32, { mediaTime: 1.2 })
    expect(callbacks.size).toBe(1)

    // Pausing stops rescheduling after the pending callback fires.
    await wrapper.setProps({ playing: false })
    await flushPromises()
    const [id3, cb3] = Array.from(callbacks.entries())[0]!
    callbacks.delete(id3)
    cb3(48, { mediaTime: 1.3 })
    expect(callbacks.size).toBe(0)

    wrapper.unmount()
  })

  it('aligns local video time using preTriggerOffset so masterTime=0 seeks to trigger instant', async () => {
    const wrapper = mount(StoryboardPlayer, {
      props: {
        camera: {
          alert_id: 'a1',
          camera_id: 'cam_02',
          trigger_timestamp: 1000.5,
          metadata_url: '/api/replay/a1/metadata',
          video_url: '/api/replay/a1/video',
          signals_url: '/api/replay/a1/signals',
          trigger_offset_s: 0.5,
        },
        masterTime: 0,
        playing: false,
        speed: 1,
        preTriggerOffset: 2,
      },
    })
    await flushPromises()

    const videoEl = wrapper.get('video').element as HTMLVideoElement
    Object.defineProperty(videoEl, 'duration', { value: 10, configurable: true })
    await wrapper.get('video').trigger('loadedmetadata')
    await flushPromises()

    // local = masterTime (0) - trigger_offset_s (0.5) + preTriggerOffset (2.0) = 1.5s
    expect(videoEl.currentTime).toBeCloseTo(1.5, 4)
    wrapper.unmount()
  })
})
