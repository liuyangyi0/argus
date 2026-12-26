import { ref, computed, onBeforeUnmount, unref, type Ref } from 'vue'
import { message } from 'ant-design-vue'
import { getStoryboard, getReplayMetadata } from '../api'
import type { StoryboardCamera } from '../types/api'

/**
 * Multi-camera synchronous replay controller.
 *
 * Owns a single "master clock" measured in seconds from the primary alert's
 * trigger_timestamp. Each storyboard camera maps its own video timeline as:
 *   `localTime = masterTime - camera.trigger_offset_s + preTriggerOffset`
 * where `preTriggerOffset = trigger_frame_index / fps` is how many seconds
 * of pre-trigger footage precede that clip's own trigger instant.
 * That guarantees `masterTime = 0` aligns every camera at the exact same
 * physical trigger moment regardless of differing pre-trigger durations.
 *
 * The controller is playback-authoritative. Individual StoryboardPlayer
 * components observe masterTime and advance their own <video>.currentTime —
 * they never drive the clock themselves. This keeps all cameras locked to
 * the same wall-clock moment even when one player stalls or buffers.
 */
type MaybeRef<T> = T | Ref<T>

export function useStoryboardController(alertId: MaybeRef<string>) {
  const cameras = ref<StoryboardCamera[]>([])
  const loading = ref(true)
  const error = ref<string | null>(null)

  // Per-camera total duration (seconds) and pre-trigger offset (trigger_frame_index / fps).
  // The timeline scrubber spans the widest camera so we include all pre/post context.
  const durations = ref<Record<string, number>>({})
  const preTriggerOffsets = ref<Record<string, number>>({})

  // Master clock (seconds from primary alert's trigger).
  // 0 == primary alert's trigger instant; camera i's own trigger is at
  // masterTime = cam.trigger_offset_s (localTime = preTriggerOffsets[alert_id]).
  const masterTime = ref(0)
  const playing = ref(false)
  const speed = ref(1)
  let loadGeneration = 0

  function isCurrentLoad(generation: number, currentAlertId: string): boolean {
    return generation === loadGeneration && currentAlertId === unref(alertId)
  }

  // Scrubber bounds — computed from per-camera durations, trigger offsets,
  // and pre-trigger offsets so every clip's [0, duration] maps accurately
  // onto [trigger_offset_s - preTriggerOffset, trigger_offset_s - preTriggerOffset + duration].
  const timelineStart = computed(() => {
    if (cameras.value.length === 0) return 0
    let min = Infinity
    for (const cam of cameras.value) {
      const preTrigger = preTriggerOffsets.value[cam.alert_id] ?? 0
      const clipStart = cam.trigger_offset_s - preTrigger
      if (clipStart < min) min = clipStart
    }
    return Number.isFinite(min) ? min : 0
  })

  const timelineEnd = computed(() => {
    if (cameras.value.length === 0) return 0
    let max = -Infinity
    for (const cam of cameras.value) {
      const preTrigger = preTriggerOffsets.value[cam.alert_id] ?? 0
      const dur = durations.value[cam.alert_id] || 0
      const clipEnd = cam.trigger_offset_s - preTrigger + dur
      if (clipEnd > max) max = clipEnd
    }
    return Number.isFinite(max) ? max : 0
  })

  /** Seconds duration of the shared timeline. Never negative. */
  const timelineDuration = computed(
    () => Math.max(0, timelineEnd.value - timelineStart.value),
  )

  /* ── Master clock — uses requestAnimationFrame with wall-clock deltas so
   *    playback is smooth and survives tab-suspend / speed changes. ──       */

  let rafId = 0
  let lastTs = 0

  function tick(now: number): void {
    if (!playing.value) {
      rafId = 0
      return
    }
    if (lastTs === 0) lastTs = now
    const deltaS = ((now - lastTs) / 1000) * speed.value
    lastTs = now
    const next = masterTime.value + deltaS
    if (next >= timelineEnd.value) {
      masterTime.value = timelineEnd.value
      playing.value = false
      rafId = 0
      return
    }
    masterTime.value = next
    rafId = requestAnimationFrame(tick)
  }

  function play(): void {
    if (playing.value) return
    if (cameras.value.length === 0) return
    // Seek master to start if we are at the end.
    if (masterTime.value >= timelineEnd.value - 0.05) {
      masterTime.value = timelineStart.value
    }
    playing.value = true
    lastTs = 0
    rafId = requestAnimationFrame(tick)
  }

  function pause(): void {
    playing.value = false
    lastTs = 0
    if (rafId) {
      cancelAnimationFrame(rafId)
      rafId = 0
    }
  }

  function togglePlay(): void {
    if (playing.value) pause()
    else play()
  }

  function seek(t: number): void {
    const clamped = Math.min(
      Math.max(t, timelineStart.value),
      timelineEnd.value,
    )
    masterTime.value = clamped
    // Restart raf loop on next frame so tick() picks up the new time cleanly.
    lastTs = 0
  }

  function setSpeed(s: number): void {
    speed.value = s
    // lastTs reset so the next tick doesn't double-count time.
    lastTs = 0
  }

  /** Report a camera's loaded video duration. Used for scrubber bounds. */
  function reportDuration(alertId: string, durationS: number): void {
    if (!isFinite(durationS) || durationS <= 0) return
    durations.value = { ...durations.value, [alertId]: durationS }
  }

  /** Report a camera clip's pre-trigger offset (trigger_frame_index / fps). */
  function reportPreTriggerOffset(alertId: string, offsetS: number): void {
    if (!isFinite(offsetS) || offsetS < 0) return
    preTriggerOffsets.value = { ...preTriggerOffsets.value, [alertId]: offsetS }
  }

  /* ── Data loading ── */

  async function load(): Promise<void> {
    const currentAlertId = unref(alertId)
    const generation = ++loadGeneration
    if (!currentAlertId) {
      pause()
      cameras.value = []
      durations.value = {}
      preTriggerOffsets.value = {}
      error.value = '缺少告警 ID'
      loading.value = false
      return
    }

    pause()
    loading.value = true
    error.value = null
    durations.value = {}
    preTriggerOffsets.value = {}
    try {
      const res = await getStoryboard(currentAlertId)
      if (!isCurrentLoad(generation, currentAlertId)) return
      const list = (res?.cameras ?? []).slice(0, 4) // Hard cap
      cameras.value = list
      // Pre-fetch durations and pre-trigger offsets from metadata so the
      // scrubber and trigger alignment are accurate before <video> loads.
      await Promise.all(
        list.map(async (c) => {
          try {
            const meta = await getReplayMetadata(c.alert_id)
            const fps = meta?.fps || 15
            const frames = meta?.frame_count || 0
            const triggerFrameIdx = typeof meta?.trigger_frame_index === 'number'
              && Number.isFinite(meta.trigger_frame_index)
              ? Math.max(0, meta.trigger_frame_index)
              : 0
            if (fps > 0) {
              if (!isCurrentLoad(generation, currentAlertId)) return
              reportPreTriggerOffset(c.alert_id, triggerFrameIdx / fps)
              if (frames > 0) {
                reportDuration(c.alert_id, frames / fps)
              }
            }
          } catch (e) {
            // Swallow — the <video> will later report duration via reportDuration.
          }
        }),
      )
      if (!isCurrentLoad(generation, currentAlertId)) return
      // Default master time = 0 (primary trigger instant), clamped to valid range.
      if (timelineEnd.value > timelineStart.value) {
        masterTime.value = Math.min(Math.max(0, timelineStart.value), timelineEnd.value)
      } else {
        masterTime.value = 0
      }
    } catch (e) {
      if (!isCurrentLoad(generation, currentAlertId)) return
      const msg = e instanceof Error ? e.message : '多机位回放加载失败'
      error.value = msg
      message.error(msg)
      cameras.value = []
    } finally {
      if (isCurrentLoad(generation, currentAlertId)) {
        loading.value = false
      }
    }
  }

  /* ── Keyboard shortcuts (Space, ←, →) ── */

  function handleKeydown(e: KeyboardEvent): void {
    if (
      e.target instanceof HTMLInputElement ||
      e.target instanceof HTMLTextAreaElement ||
      e.target instanceof HTMLSelectElement
    ) return
    switch (e.key) {
      case ' ':
        e.preventDefault()
        togglePlay()
        break
      case 'ArrowLeft':
        e.preventDefault()
        seek(masterTime.value - 1)
        break
      case 'ArrowRight':
        e.preventDefault()
        seek(masterTime.value + 1)
        break
      case 'Home':
        seek(timelineStart.value)
        break
      case 'End':
        seek(timelineEnd.value)
        break
    }
  }

  /* ── Lifecycle ── */

  onBeforeUnmount(() => {
    pause()
  })

  return {
    // state
    cameras,
    loading,
    error,
    masterTime,
    playing,
    speed,
    durations,
    preTriggerOffsets,
    // computed
    timelineStart,
    timelineEnd,
    timelineDuration,
    // actions
    load,
    play,
    pause,
    togglePlay,
    seek,
    setSpeed,
    reportDuration,
    reportPreTriggerOffset,
    handleKeydown,
  }
}
