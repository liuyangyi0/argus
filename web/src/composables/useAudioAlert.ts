import { ref } from 'vue'

export interface AudioAlertPayload {
  type?: string
  severity?: string
  alert_id?: string
  camera_id?: string
  sound?: string
  voice_template?: string
  enabled?: boolean
}

const STORAGE_KEY = 'argus.audio_alerts.muted'

function readStoredMute(): boolean {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return false
    return window.localStorage.getItem(STORAGE_KEY) === 'true'
  } catch {
    return false
  }
}

function persistMute(value: boolean): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return
    window.localStorage.setItem(STORAGE_KEY, value ? 'true' : 'false')
  } catch {
    // Ignore storage errors (private mode / test sandboxes)
  }
}

const audioMuted = ref(readStoredMute())
let audioCtx: AudioContext | null = null

function getAudioContext(): AudioContext | null {
  if (typeof window === 'undefined') return null
  const Ctor = window.AudioContext
    ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
  if (!Ctor) return null
  try {
    if (!audioCtx || audioCtx.state === 'closed') {
      audioCtx = new Ctor()
    }
    if (audioCtx.state === 'suspended' && typeof audioCtx.resume === 'function') {
      void audioCtx.resume().catch(() => {})
    }
    return audioCtx
  } catch {
    return null
  }
}

function scheduleTone(ctx: AudioContext, freq: number, startOffset: number, duration: number): void {
  const osc = ctx.createOscillator()
  const gain = ctx.createGain()
  osc.connect(gain)
  gain.connect(ctx.destination)

  osc.frequency.value = freq
  osc.type = 'sine'

  const startTime = ctx.currentTime + startOffset
  gain.gain.setValueAtTime(0.3, startTime)
  gain.gain.exponentialRampToValueAtTime(0.001, startTime + duration)
  osc.start(startTime)
  osc.stop(startTime + duration)
}

function formatVoiceText(payload: AudioAlertPayload): string {
  const camera = payload.camera_id || '监控摄像头'
  const severity = (payload.severity || 'medium').toLowerCase()
  const severityZh: Record<string, string> = {
    high: '高级别',
    medium: '中级别',
    low: '低级别',
    info: '提示级别',
  }
  const template = payload.voice_template?.trim()
  if (template) {
    return template
      .replace(/\{camera\}/g, camera)
      .replace(/\{camera_id\}/g, camera)
      .replace(/\{severity\}/g, severityZh[severity] || severity)
  }
  return `${camera} ${severityZh[severity] || ''}告警`
}

function speakAlert(payload: AudioAlertPayload): void {
  if (typeof window === 'undefined') return
  const synth = window.speechSynthesis
  const UtteranceCtor = window.SpeechSynthesisUtterance
  if (!synth || typeof synth.speak !== 'function' || !UtteranceCtor) return
  try {
    const utterance = new UtteranceCtor(formatVoiceText(payload))
    utterance.lang = 'zh-CN'
    synth.speak(utterance)
  } catch {
    // Speech synthesis may be unavailable or blocked by autoplay policy
  }
}

export function playAudioAlert(payload: AudioAlertPayload): void {
  if (audioMuted.value) return
  if (payload.enabled === false) return

  const severity = (payload.severity || 'medium').toLowerCase()
  const sound = payload.sound || (severity === 'high' ? 'beep_double' : 'beep_single')

  const freqMap: Record<string, number> = {
    high: 880,
    medium: 660,
    low: 440,
    info: 330,
  }
  const durMap: Record<string, number> = {
    high: 0.35,
    medium: 0.25,
    low: 0.15,
    info: 0.1,
  }
  const freq = freqMap[severity] ?? 660
  const dur = durMap[severity] ?? 0.25

  const ctx = getAudioContext()
  if (ctx) {
    try {
      scheduleTone(ctx, freq, 0, dur)
      if (sound === 'beep_double' || sound === 'beep_double_voice' || (severity === 'high' && sound !== 'beep_single')) {
        scheduleTone(ctx, freq, dur + 0.1, dur)
      }
    } catch {
      // Audio API may be blocked or unavailable
    }
  }

  if (sound === 'beep_double_voice' || Boolean(payload.voice_template?.trim())) {
    speakAlert(payload)
  }
}

export function setAudioMuted(muted: boolean): void {
  audioMuted.value = muted
  persistMute(muted)
  if (muted && typeof window !== 'undefined' && window.speechSynthesis && typeof window.speechSynthesis.cancel === 'function') {
    try {
      window.speechSynthesis.cancel()
    } catch {
      // ignore
    }
  }
}

export function toggleAudioMute(): void {
  setAudioMuted(!audioMuted.value)
}

export function useAudioAlert() {
  return {
    audioMuted,
    setAudioMuted,
    toggleAudioMute,
    playAudioAlert,
  }
}

export { audioMuted }
