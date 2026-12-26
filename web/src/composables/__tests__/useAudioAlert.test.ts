import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { audioMuted, playAudioAlert, setAudioMuted, toggleAudioMute } from '../useAudioAlert'

describe('useAudioAlert', () => {
  const oscStart = vi.fn()
  const oscStop = vi.fn()
  const speak = vi.fn()
  const cancel = vi.fn()

  class FakeAudioContext {
    state = 'running'
    currentTime = 0
    destination = {}
    createOscillator() {
      return {
        frequency: { value: 0 },
        type: 'sine',
        connect: vi.fn(),
        start: oscStart,
        stop: oscStop,
      }
    }
    createGain() {
      return {
        gain: {
          setValueAtTime: vi.fn(),
          exponentialRampToValueAtTime: vi.fn(),
        },
        connect: vi.fn(),
      }
    }
    resume() {
      return Promise.resolve()
    }
  }

  class FakeUtterance {
    text: string
    lang = ''
    constructor(text: string) {
      this.text = text
    }
  }

  beforeEach(() => {
    oscStart.mockReset()
    oscStop.mockReset()
    speak.mockReset()
    cancel.mockReset()
    setAudioMuted(false)
    vi.stubGlobal('AudioContext', FakeAudioContext)
    vi.stubGlobal('speechSynthesis', { speak, cancel })
    vi.stubGlobal('SpeechSynthesisUtterance', FakeUtterance)
  })

  afterEach(() => {
    setAudioMuted(false)
    vi.unstubAllGlobals()
  })

  it('plays double beep and speech synthesis for beep_double_voice alerts', () => {
    playAudioAlert({
      severity: 'high',
      camera_id: 'cam_01',
      sound: 'beep_double_voice',
      voice_template: '{camera} 发生高级别告警',
    })

    expect(oscStart).toHaveBeenCalledTimes(2)
    expect(speak).toHaveBeenCalledTimes(1)
    expect((speak.mock.calls[0]![0] as FakeUtterance).text).toBe('cam_01 发生高级别告警')
  })

  it('honors mute state via toggleAudioMute and cancels ongoing speech', () => {
    toggleAudioMute()
    expect(audioMuted.value).toBe(true)
    expect(cancel).toHaveBeenCalledTimes(1)

    playAudioAlert({
      severity: 'high',
      camera_id: 'cam_01',
      sound: 'beep_double_voice',
      voice_template: '{camera} 高危',
    })

    expect(oscStart).not.toHaveBeenCalled()
    expect(speak).not.toHaveBeenCalled()

    toggleAudioMute()
    expect(audioMuted.value).toBe(false)
    playAudioAlert({ severity: 'low', sound: 'beep_single' })
    expect(oscStart).toHaveBeenCalledTimes(1)
    expect(speak).not.toHaveBeenCalled()
  })
})
