import { describe, it, expect, vi, beforeEach } from 'vitest'
import { PlayerFactory } from '../PlayerFactory'
import { api } from '../../../api/client'

vi.mock('../../../api/client', () => ({
  api: {
    get: vi.fn(),
  },
}))

describe('PlayerFactory', () => {
  const dummyVideoEl = document.createElement('video')

  beforeEach(() => {
    vi.resetAllMocks()
  })

  it('connects to WebRTC when go2rtc supports it', async () => {
    // Backend streaming endpoints use the standard {code,msg,data} envelope.
    vi.mocked(api.get).mockResolvedValue({
      data: {
        code: 0,
        msg: 'ok',
        data: {
          camera_id: 'cam1',
          go2rtc: true,
          webrtc_ws: 'ws://localhost/webrtc',
          fallback: '/api/cameras/cam1/stream',
        }
      }
    })

    const isCancelled = vi.fn().mockReturnValue(false)
    vi.useFakeTimers()
    const promise = PlayerFactory.create('cam1', dummyVideoEl, isCancelled)
    vi.runAllTimersAsync()
    const player = await promise

    expect(api.get).toHaveBeenCalledWith('/streaming/cam1')
    expect(player).toBe(null)
    vi.useRealTimers()
  })

  it('encodes special camera IDs when requesting stream info', async () => {
    vi.mocked(api.get).mockResolvedValue({
      data: {
        code: 0,
        msg: 'ok',
        data: {
          camera_id: 'cam/a b',
          go2rtc: false,
          fallback: '/api/cameras/cam%2Fa%20b/stream',
        },
      },
    })

    const info = await PlayerFactory.fetchStreamInfo('cam/a b')
    expect(api.get).toHaveBeenCalledWith('/streaming/cam%2Fa%20b')
    expect(info?.camera_id).toBe('cam/a b')
  })

  it('unwraps the dashboard API envelope for stream info', async () => {
    vi.mocked(api.get).mockResolvedValue({
      data: {
        code: 0,
        msg: 'ok',
        data: {
          camera_id: 'cam1',
          go2rtc: true,
          webrtc_ws: 'ws://localhost/webrtc',
          mse_ws: 'ws://localhost/mse',
          fallback: '/api/cameras/cam1/stream',
        }
      }
    })

    const info = await PlayerFactory.fetchStreamInfo('cam1')

    expect(info?.go2rtc).toBe(true)
    expect(info?.webrtc_ws).toBe('ws://localhost/webrtc')
  })

  it('rejects business-error and malformed stream envelopes', async () => {
    vi.mocked(api.get)
      .mockResolvedValueOnce({
        data: { code: 50001, msg: 'stream unavailable', data: { reason: 'offline' } },
      })
      .mockResolvedValueOnce({
        data: { code: 0, msg: 'ok', data: { camera_id: 'cam1', go2rtc: 'yes' } },
      })

    await expect(PlayerFactory.fetchStreamInfo('cam1')).resolves.toBeNull()
    await expect(PlayerFactory.fetchStreamInfo('cam1')).resolves.toBeNull()
  })

  it('returns null immediately when backend advertises MJPEG fallback only', async () => {
    vi.mocked(api.get).mockResolvedValue({
      data: {
        code: 0,
        msg: 'ok',
        data: {
          camera_id: 'file_cam',
          go2rtc: false,
          fallback: '/api/cameras/file_cam/stream',
        },
      },
    })

    const isCancelled = vi.fn().mockReturnValue(false)
    const player = await PlayerFactory.create('file_cam', dummyVideoEl, isCancelled)

    expect(player).toBeNull()
    expect(api.get).toHaveBeenCalledTimes(1)
    expect(api.get).toHaveBeenCalledWith('/streaming/file_cam')
  })

  it('fails fast with an explicit reason when the video element is not mounted', async () => {
    const isCancelled = vi.fn().mockReturnValue(false)
    const onFailureReason = vi.fn()

    const player = await PlayerFactory.create(
      'cam1',
      null,
      isCancelled,
      onFailureReason,
    )

    expect(player).toBeNull()
    expect(onFailureReason).toHaveBeenCalledWith('video_element_unavailable')
    expect(api.get).not.toHaveBeenCalled()
  })

  it('returns null if stream info not found', async () => {
    vi.mocked(api.get).mockRejectedValue(new Error('Network error'))

    const isCancelled = vi.fn().mockReturnValue(false)
    vi.useFakeTimers()
    const promise = PlayerFactory.create('cam1', dummyVideoEl, isCancelled)
    vi.runAllTimersAsync()
    const player = await promise

    expect(player).toBeNull()
    vi.useRealTimers()
  })

  it('aborts retry backoff sleep immediately when signal aborts', async () => {
    vi.useFakeTimers()
    vi.mocked(api.get).mockRejectedValue(new Error('temporary error'))

    const controller = new AbortController()
    const promise = PlayerFactory.create('cam1', dummyVideoEl, () => false, undefined, controller.signal)
    await Promise.resolve()
    await Promise.resolve()
    expect(api.get).toHaveBeenCalledTimes(1)

    controller.abort()
    const player = await promise
    expect(player).toBeNull()
    expect(vi.getTimerCount()).toBe(0)
    vi.useRealTimers()
  })
})
