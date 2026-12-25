import { api } from '../../api/client'
import { logger } from '../../utils/logger'
import { STREAM_CONNECT_TIMEOUT_MS } from '../../config/constants'

const MSE_CODECS = ['avc1.640029', 'avc1.64002A', 'avc1.640033', 'avc1.42E01E',
  'hvc1.1.6.L153.B0', 'mp4a.40.2', 'mp4a.40.5', 'opus', 'flac']

const MSE_MAX_BUFFER_SECONDS = 30
const MSE_KEEP_BEHIND_SECONDS = 15
const MSE_EVICT_SAFETY_MARGIN_SECONDS = 10
const MSE_MAX_QUOTA_RETRIES = 2

export interface StreamInfo {
  camera_id: string
  go2rtc: boolean
  webrtc_ws?: string
  mse_ws?: string
  fallback: string
}

export interface PlayerInstance {
  status: 'idle' | 'connecting' | 'playing' | 'error' | 'fallback'
  onStatusChange: (status: 'idle' | 'connecting' | 'playing' | 'error' | 'fallback') => void
  onReconnectRequest: () => void
  connect(): Promise<boolean>
  destroy(): void
}

function isStreamInfo(value: unknown): value is StreamInfo {
  if (!value || typeof value !== 'object') return false
  const record = value as Record<string, unknown>
  return (
    typeof record.camera_id === 'string'
    && typeof record.go2rtc === 'boolean'
    && typeof record.fallback === 'string'
    && (record.webrtc_ws === undefined || typeof record.webrtc_ws === 'string')
    && (record.mse_ws === undefined || typeof record.mse_ws === 'string')
  )
}

function sleepWithSignal(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.resolve()
  return new Promise((resolve) => {
    const onAbort = () => {
      clearTimeout(timer)
      resolve()
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

export class WebRTCPlayer implements PlayerInstance {
  status: 'idle' | 'connecting' | 'playing' | 'error' | 'fallback' = 'connecting'
  onStatusChange: (status: 'idle' | 'connecting' | 'playing' | 'error' | 'fallback') => void = () => {}
  onReconnectRequest: () => void = () => {}

  private pc: RTCPeerConnection | null = null
  private ws: WebSocket | null = null
  private settled = false
  private remoteDescriptionSet = false
  private pendingCandidates: RTCIceCandidateInit[] = []
  private cameraId: string
  private wsUrl: string
  private videoEl: HTMLVideoElement
  private ownedStream: MediaStream | null = null
  private removeFrameListeners: (() => void) | null = null
  private cancelConnection: (() => void) | null = null

  constructor(cameraId: string, wsUrl: string, videoEl: HTMLVideoElement) {
    this.cameraId = cameraId
    this.wsUrl = wsUrl
    this.videoEl = videoEl
  }

  private setStatus(s: typeof this.status) {
    this.status = s
    this.onStatusChange(s)
  }

  private buildCandidateInit(value: unknown): RTCIceCandidateInit | null {
    if (typeof value === 'string') {
      if (!value.trim()) return null
      const firstMid = typeof this.pc?.getTransceivers === 'function'
        ? this.pc.getTransceivers()[0]?.mid
        : null
      return firstMid
        ? { candidate: value, sdpMid: firstMid }
        : { candidate: value, sdpMLineIndex: 0 }
    }
    if (value && typeof value === 'object') {
      const record = value as Record<string, unknown>
      if (typeof record.candidate !== 'string' || !record.candidate.trim()) return null
      const init: RTCIceCandidateInit = { candidate: record.candidate }
      if (typeof record.sdpMid === 'string') init.sdpMid = record.sdpMid
      if (typeof record.sdpMLineIndex === 'number') init.sdpMLineIndex = record.sdpMLineIndex
      if (init.sdpMid === undefined && init.sdpMLineIndex === undefined) {
        init.sdpMLineIndex = 0
      }
      return init
    }
    return null
  }

  private applyIceCandidate(pc: RTCPeerConnection, ws: WebSocket, init: RTCIceCandidateInit) {
    if (this.pc !== pc || this.ws !== ws) return
    try {
      const candidate = new RTCIceCandidate(init)
      void pc.addIceCandidate(candidate).catch((err) => {
        if (this.pc === pc && this.ws === ws) {
          logger.debug(`[go2rtc] Ignoring WebRTC ICE candidate error for ${this.cameraId}:`, err)
        }
      })
    } catch (err) {
      logger.debug(`[go2rtc] Ignoring invalid WebRTC ICE candidate for ${this.cameraId}:`, err)
    }
  }

  async connect(): Promise<boolean> {
    return new Promise((resolve) => {
      this.settled = false
      this.remoteDescriptionSet = false
      this.pendingCandidates.length = 0
      const settle = (ok: boolean) => { if (!this.settled) { this.settled = true; clearTimeout(timeout); resolve(ok) } }

      const timeout = setTimeout(() => {
        logger.debug(`[go2rtc] WebRTC timeout for ${this.cameraId}`)
        this.cleanup()
        settle(false)
      }, STREAM_CONNECT_TIMEOUT_MS)
      this.cancelConnection = () => {
        this.cleanup()
        settle(false)
      }
      const failConnection = () => {
        const wasPlaying = this.settled && this.status === 'playing'
        this.cleanup()
        if (!this.settled) settle(false)
        else if (wasPlaying) {
          // The initial connect promise is already resolved. Clearing media
          // alone would leave the owner reporting "playing" indefinitely.
          this.setStatus('error')
          this.onReconnectRequest()
        }
      }

      try {
        this.ws = new WebSocket(this.wsUrl)
        const ws = this.ws
        this.ws.onopen = () => {
          if (this.ws !== ws) return
          try {
            const pc = new RTCPeerConnection({ iceServers: [{ urls: 'stun:stun.l.google.com:19302' }] })
            this.pc = pc
            pc.ontrack = (event) => {
              if (this.pc !== pc || this.ws !== ws) return
              if (this.videoEl && event.streams[0]) {
                this.removeFrameListeners?.()
                this.ownedStream = event.streams[0]
                const stream = this.ownedStream
                const frameReady = () => {
                  if (this.pc !== pc || this.ws !== ws || this.ownedStream !== stream
                    || this.videoEl.srcObject !== stream || this.videoEl.paused
                    || this.videoEl.readyState < 2 || this.videoEl.videoWidth <= 0 || this.videoEl.videoHeight <= 0) return
                  this.removeFrameListeners?.()
                  this.removeFrameListeners = null
                  this.setStatus('playing')
                  settle(true)
                }
                this.videoEl.addEventListener('loadeddata', frameReady)
                this.videoEl.addEventListener('playing', frameReady)
                this.removeFrameListeners = () => {
                  this.videoEl.removeEventListener('loadeddata', frameReady)
                  this.videoEl.removeEventListener('playing', frameReady)
                }
                this.videoEl.srcObject = stream
                try {
                  void this.videoEl.play().catch(() => {
                    if (this.pc === pc && this.ws === ws && this.ownedStream === stream) failConnection()
                  })
                } catch { failConnection() }
              }
            }
            pc.onconnectionstatechange = () => {
              if (this.pc !== pc || this.ws !== ws) return
              if (pc.connectionState === 'failed' || pc.connectionState === 'disconnected') {
                // Initial ICE/media failure must settle false so the factory
                // can try MSE; it must not restart WebRTC indefinitely.
                failConnection()
              }
            }
            pc.onicecandidate = (event) => {
              if (this.pc !== pc || this.ws !== ws) return
              if (event.candidate && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: 'webrtc/candidate', value: event.candidate.candidate }))
              }
            }
            pc.addTransceiver('video', { direction: 'recvonly' })
            pc.addTransceiver('audio', { direction: 'recvonly' })
            void pc.createOffer().then(async (offer) => {
              if (this.pc !== pc || this.ws !== ws) return
              await pc.setLocalDescription(offer)
              if (this.pc !== pc || this.ws !== ws) return
              ws?.send(JSON.stringify({ type: 'webrtc/offer', value: offer.sdp }))
            }).catch(() => {
              if (this.pc !== pc || this.ws !== ws) return
              failConnection()
            })
          } catch {
            if (this.ws === ws) failConnection()
          }
        }

        this.ws.onmessage = (event) => {
          if (this.ws !== ws) return
          const pc = this.pc
          try {
            const msg: unknown = JSON.parse(event.data)
            if (!msg || typeof msg !== 'object') throw new Error('Invalid WebRTC message')
            const payload = msg as { type?: unknown; value?: unknown }
            if (payload.type === 'webrtc/answer' && pc) {
              if (typeof payload.value !== 'string') throw new Error('Invalid WebRTC answer')
              void pc.setRemoteDescription(new RTCSessionDescription({ type: 'answer', sdp: payload.value }))
                .then(() => {
                  if (this.pc !== pc || this.ws !== ws) return
                  this.remoteDescriptionSet = true
                  const queued = this.pendingCandidates.splice(0)
                  for (const init of queued) {
                    this.applyIceCandidate(pc, ws, init)
                  }
                })
                .catch(() => { if (this.pc === pc && this.ws === ws) failConnection() })
            } else if (payload.type === 'webrtc/candidate' && pc) {
              const init = this.buildCandidateInit(payload.value)
              if (!init) {
                logger.debug(`[go2rtc] Ignoring empty/malformed WebRTC candidate for ${this.cameraId}`)
                return
              }
              if (!this.remoteDescriptionSet) {
                this.pendingCandidates.push(init)
              } else {
                this.applyIceCandidate(pc, ws, init)
              }
            }
          } catch {
            if (this.ws === ws) failConnection()
          }
        }

        this.ws.onerror = () => {
          if (this.ws === ws) failConnection()
        }

        this.ws.onclose = () => {
          if (this.ws !== ws) return
          if (!this.settled) {
            this.cleanup()
            settle(false)
          }
        }
      } catch {
        settle(false)
      }
    })
  }

  private cleanup() {
    this.remoteDescriptionSet = false
    this.pendingCandidates.length = 0
    this.removeFrameListeners?.()
    this.removeFrameListeners = null
    if (this.pc) {
      this.pc.onconnectionstatechange = null
      this.pc.ontrack = null
      this.pc.onicecandidate = null
      this.pc.close()
      this.pc = null
    }
    if (this.ws) {
      this.ws.onopen = null
      this.ws.onclose = null
      this.ws.onerror = null
      this.ws.onmessage = null
      this.ws.close()
      this.ws = null
    }
    const stream = this.ownedStream
    if (stream) {
      for (const track of stream.getTracks()) track.stop()
      if (this.videoEl.srcObject === stream) this.videoEl.srcObject = null
      this.ownedStream = null
    }
  }

  destroy() {
    this.cancelConnection?.()
    this.cancelConnection = null
    this.cleanup()
  }
}

export class MSEPlayer implements PlayerInstance {
  status: 'idle' | 'connecting' | 'playing' | 'error' | 'fallback' = 'connecting'
  onStatusChange: (status: 'idle' | 'connecting' | 'playing' | 'error' | 'fallback') => void = () => {}
  onReconnectRequest: () => void = () => {}

  private mseWs: WebSocket | null = null
  private mediaSource: MediaSource | null = null
  private sourceBuffer: SourceBuffer | null = null
  private sourceOpenHandler: (() => void) | null = null
  private updateEndHandler: (() => void) | null = null
  private objectUrl: string | null = null
  private bufferQueue: ArrayBuffer[] = []
  private settled = false
  private quotaRetryCount = 0
  private MAX_MSE_BUFFER_QUEUE = 30
  private cameraId: string
  private wsUrl: string
  private videoEl: HTMLVideoElement
  private cancelConnection: (() => void) | null = null

  constructor(cameraId: string, wsUrl: string, videoEl: HTMLVideoElement) {
    this.cameraId = cameraId
    this.wsUrl = wsUrl
    this.videoEl = videoEl
  }

  private setStatus(s: typeof this.status) {
    this.status = s
    this.onStatusChange(s)
  }

  private evictBufferedRanges(aggressive = false): boolean {
    const sb = this.sourceBuffer
    if (!sb || sb.updating) return false
    const buffered = sb.buffered
    if (!buffered || buffered.length === 0) return false
    try {
      const start = buffered.start(0)
      const end = buffered.end(buffered.length - 1)
      const currentTime = Number.isFinite(this.videoEl.currentTime) ? this.videoEl.currentTime : 0
      const totalBuffered = end - start
      if (aggressive) {
        const targetEnd = currentTime > start + 2
          ? currentTime - 2
          : start + Math.max(0, totalBuffered * 0.5)
        if (targetEnd > start + 0.1) {
          sb.remove(start, targetEnd)
          return true
        }
        return false
      }
      const safeEvictLimit = currentTime - MSE_EVICT_SAFETY_MARGIN_SECONDS
      if (totalBuffered > MSE_MAX_BUFFER_SECONDS && safeEvictLimit > start + MSE_KEEP_BEHIND_SECONDS) {
        const removeEnd = Math.min(safeEvictLimit, end - MSE_KEEP_BEHIND_SECONDS)
        if (removeEnd > start + 1) {
          sb.remove(start, removeEnd)
          return true
        }
      } else if (totalBuffered > MSE_MAX_BUFFER_SECONDS * 2 && end - MSE_KEEP_BEHIND_SECONDS > start + 1) {
        sb.remove(start, end - MSE_KEEP_BEHIND_SECONDS)
        return true
      }
    } catch (err) {
      logger.debug(`[go2rtc] MSE eviction skipped for ${this.cameraId}:`, err)
    }
    return false
  }

  private isQuotaExceededError(err: unknown): boolean {
    return (err instanceof DOMException && err.name === 'QuotaExceededError')
      || (err instanceof Error && err.name === 'QuotaExceededError')
  }

  private appendChunk(chunk: ArrayBuffer, failConnection: () => void) {
    const sb = this.sourceBuffer
    if (!sb) return
    try {
      sb.appendBuffer(chunk)
      this.quotaRetryCount = 0
    } catch (err) {
      if (this.isQuotaExceededError(err) && this.quotaRetryCount < MSE_MAX_QUOTA_RETRIES) {
        this.quotaRetryCount++
        this.bufferQueue.unshift(chunk)
        if (this.evictBufferedRanges(true)) {
          // If remove() completed synchronously (e.g. test double), retry now;
          // otherwise updateend will drain the re-queued chunk.
          if (this.sourceBuffer === sb && !sb.updating && this.bufferQueue.length > 0) {
            const retryChunk = this.bufferQueue.shift()!
            try {
              sb.appendBuffer(retryChunk)
              this.quotaRetryCount = 0
              return
            } catch (retryErr) {
              logger.warn(`[go2rtc] MSE appendBuffer retry failed for ${this.cameraId}:`, retryErr)
            }
          } else {
            return
          }
        }
      }
      logger.warn(`[go2rtc] MSE appendBuffer failed for ${this.cameraId}:`, err)
      failConnection()
    }
  }

  async connect(): Promise<boolean> {
    if (!('MediaSource' in window)) return false

    return new Promise((resolve) => {
      this.settled = false
      this.quotaRetryCount = 0
      const settle = (ok: boolean) => { if (!this.settled) { this.settled = true; clearTimeout(timeout); resolve(ok) } }

      const timeout = setTimeout(() => {
        logger.warn(`[go2rtc] MSE timeout for ${this.cameraId}`)
        this.cleanup()
        settle(false)
      }, STREAM_CONNECT_TIMEOUT_MS)
      this.cancelConnection = () => {
        this.cleanup()
        settle(false)
      }
      const failConnection = () => {
        const wasPlaying = this.settled && this.status === 'playing'
        this.cleanup()
        if (!this.settled) settle(false)
        else if (wasPlaying) {
          this.setStatus('error')
          this.onReconnectRequest()
        }
      }

      try {
        if (!this.videoEl) {
          settle(false)
          return
        }
        this.mediaSource = new MediaSource()
        const ownedSource = this.mediaSource
        this.videoEl.srcObject = null
        this.objectUrl = URL.createObjectURL(this.mediaSource)
        this.videoEl.src = this.objectUrl

        this.sourceOpenHandler = () => {
          if (this.mediaSource !== ownedSource) return
          this.mseWs = new WebSocket(this.wsUrl)
          this.mseWs.binaryType = 'arraybuffer'
          const socket = this.mseWs
          // A connected WebSocket alone does not subscribe to go2rtc MSE.
          // Negotiate this browser's supported codecs before awaiting media.
          socket.onopen = () => {
            if (this.mseWs !== socket || this.mediaSource !== ownedSource) return
            try {
              const codecs = MSE_CODECS.filter(codec => MediaSource.isTypeSupported(`video/mp4; codecs="${codec}"`))
              if (!codecs.length) throw new Error('No supported MSE codecs')
              socket.send(JSON.stringify({ type: 'mse', value: codecs.join(',') }))
            } catch {
              failConnection()
            }
          }

          socket.onmessage = (event) => {
            if (this.mseWs !== socket || this.mediaSource !== ownedSource) return
            if (typeof event.data === 'string') {
              try {
                const msg: unknown = JSON.parse(event.data)
                if (!msg || typeof msg !== 'object') throw new Error('Invalid MSE message')
                const payload = msg as { type?: unknown; value?: unknown }
                if (payload.type === 'mse' && typeof payload.value === 'string' && payload.value && this.mediaSource) {
                  this.sourceBuffer = this.mediaSource.addSourceBuffer(payload.value)
                  this.sourceBuffer.mode = 'segments'
                  const sb = this.sourceBuffer
                  this.updateEndHandler = () => {
                    if (this.sourceBuffer !== sb || this.mseWs !== socket) return
                    if (this.evictBufferedRanges(false)) return
                    if (this.bufferQueue.length > 0 && !sb.updating) {
                      this.appendChunk(this.bufferQueue.shift()!, failConnection)
                    }
                  }
                  sb.addEventListener('updateend', this.updateEndHandler)
                }
              } catch (err) {
                logger.warn(`[go2rtc] MSE message handling failed for ${this.cameraId}:`, err)
                failConnection()
              }
            } else if (event.data instanceof ArrayBuffer && this.sourceBuffer) {
              if (!this.settled) {
                this.setStatus('playing')
                settle(true)
              }
              if (this.bufferQueue.length >= this.MAX_MSE_BUFFER_QUEUE) {
                this.bufferQueue.splice(
                  0,
                  this.bufferQueue.length - this.MAX_MSE_BUFFER_QUEUE + 1,
                )
              }
              if (this.sourceBuffer.updating) {
                this.bufferQueue.push(event.data)
              } else {
                this.appendChunk(event.data, failConnection)
              }
            }
          }

          socket.onerror = () => {
            if (this.mseWs !== socket) return
            failConnection()
          }

          socket.onclose = () => {
            if (this.mseWs !== socket) return
            failConnection()
          }
        }
        this.mediaSource.addEventListener('sourceopen', this.sourceOpenHandler)
        const playbackFailed = () => {
          if (this.mediaSource !== ownedSource) return
          failConnection()
        }
        // Replacing src after a WebRTC attempt can leave the element paused,
        // even with autoplay. Explicitly resume this owned MSE source.
        try { void this.videoEl.play().catch(playbackFailed) } catch { playbackFailed() }
      } catch {
        settle(false)
      }
    })
  }

  private cleanup() {
    this.quotaRetryCount = 0
    if (this.mseWs) {
      this.mseWs.onopen = null
      this.mseWs.onclose = null
      this.mseWs.onerror = null
      this.mseWs.onmessage = null
      this.mseWs.close()
      this.mseWs = null
    }
    this.bufferQueue.length = 0
    if (this.sourceBuffer && this.updateEndHandler) {
      this.sourceBuffer.removeEventListener('updateend', this.updateEndHandler)
    }
    if (this.mediaSource && this.sourceOpenHandler) {
      this.mediaSource.removeEventListener('sourceopen', this.sourceOpenHandler)
    }
    if (
      this.mediaSource
      && this.mediaSource.readyState === 'open'
      && this.sourceBuffer
    ) {
      try { this.mediaSource.removeSourceBuffer(this.sourceBuffer) } catch { /* ignore */ }
    }
    this.sourceBuffer = null
    this.updateEndHandler = null
    this.sourceOpenHandler = null
    if (this.mediaSource && this.mediaSource.readyState === 'open') {
      try { this.mediaSource.endOfStream() } catch { /* ignore */ }
    }
    this.mediaSource = null
    // A newer WebRTC/MSE player may already own this shared element. Revoke
    // our URL regardless, but detach only media that still belongs to us.
    if (
      this.objectUrl
      && this.videoEl.getAttribute('src') === this.objectUrl
      && this.videoEl.srcObject == null
    ) {
      this.videoEl.removeAttribute('src')
      if (typeof this.videoEl.load === 'function') this.videoEl.load()
    }
    if (this.objectUrl) {
      URL.revokeObjectURL(this.objectUrl)
      this.objectUrl = null
    }
  }

  destroy() {
    this.cancelConnection?.()
    this.cancelConnection = null
    this.cleanup()
  }
}

export class PlayerFactory {
  static async fetchStreamInfo(cameraId: string, signal?: AbortSignal): Promise<StreamInfo | null> {
    try {
      const path = `/streaming/${encodeURIComponent(cameraId)}`
      const resp = signal ? await api.get(path, { signal }) : await api.get(path)
      const payload = resp.data
      if (
        payload &&
        typeof payload === 'object' &&
        'code' in payload &&
        'data' in payload
      ) {
        if (payload.code !== 0) return null
        return isStreamInfo(payload.data) ? payload.data : null
      }
      return isStreamInfo(payload) ? payload : null
    } catch (e) {
      logger.debug(`[go2rtc] fetchStreamInfo failed for ${cameraId}:`, e)
      return null
    }
  }

  private static async connectPlayer(player: PlayerInstance, signal?: AbortSignal): Promise<boolean> {
    if (signal?.aborted) {
      player.destroy()
      return false
    }
    const abort = () => player.destroy()
    signal?.addEventListener('abort', abort, { once: true })
    try {
      return await player.connect()
    } catch (error) {
      player.destroy()
      throw error
    } finally {
      signal?.removeEventListener('abort', abort)
    }
  }

  static async create(
    cameraId: string,
    videoEl: HTMLVideoElement | null,
    isCancelled: () => boolean,
    onFailureReason?: (reason: string) => void,
    signal?: AbortSignal,
  ): Promise<PlayerInstance | null> {
    const cancelled = () => isCancelled() || Boolean(signal?.aborted)
    if (cancelled()) return null
    if (!videoEl) {
      onFailureReason?.('video_element_unavailable')
      return null
    }

    const MAX_RETRIES = 3
    const RETRY_BASE_MS = 2000

    for (let attempt = 0; attempt <= MAX_RETRIES; attempt++) {
      if (cancelled()) return null

      if (attempt > 0) {
        await sleepWithSignal(RETRY_BASE_MS * Math.pow(2, attempt - 1), signal)
        if (cancelled()) return null
      }

      const info = await this.fetchStreamInfo(cameraId, signal)
      if (cancelled()) return null

      if (!info) {
        if (attempt === MAX_RETRIES) {
          onFailureReason?.('stream_info_unavailable')
          return null
        }
        continue
      }

      if (info.go2rtc) {
        if (info.webrtc_ws && videoEl) {
          const player = new WebRTCPlayer(cameraId, info.webrtc_ws, videoEl)
          const ok = await this.connectPlayer(player, signal)
          if (cancelled()) { player.destroy(); return null }
          if (ok) return player
          onFailureReason?.('webrtc_failed')
          player.destroy()
        }
        if (info.mse_ws && videoEl) {
          const player = new MSEPlayer(cameraId, info.mse_ws, videoEl)
          const ok = await this.connectPlayer(player, signal)
          if (cancelled()) { player.destroy(); return null }
          if (ok) return player
          onFailureReason?.('mse_failed')
          player.destroy()
        }
      } else {
        onFailureReason?.('go2rtc_unavailable')
        break
      }
    }
    return null
  }
}
