<script setup lang="ts">
import { computed } from 'vue'
import type { CameraHealth } from '../../types/api'

const props = defineProps<{
  health?: CameraHealth | null
  /** Fallback when health is unavailable (e.g. health monitor disabled). */
  connected?: boolean
}>()

const palette: Record<string, { color: string; label: string }> = {
  healthy: { color: '#52c41a', label: '正常' },
  ok: { color: '#52c41a', label: '正常' },
  degraded: { color: '#faad14', label: '降级' },
  blocked: { color: '#faad14', label: '场景阻断' },
  paused: { color: '#faad14', label: '已暂停' },
  warning: { color: '#faad14', label: '等待中' },
  stale: { color: '#ff4d4f', label: '画面停滞' },
  unhealthy: { color: '#ff4d4f', label: '异常' },
  error: { color: '#ff4d4f', label: '异常' },
  offline: { color: '#bfbfbf', label: '离线' },
  unknown: { color: '#bfbfbf', label: '未知' },
}

const HEALTHY_SCENE_GUARD_STATES = new Set(['ok', 'matched', 'usable', 'disabled'])

const meta = computed(() => {
  const h = props.health
  const legacyStatus = (h?.status ?? '').toLowerCase()
  if (legacyStatus && palette[legacyStatus]) return palette[legacyStatus]

  if (h && typeof h === 'object') {
    const captureState = typeof h.capture_state === 'string' ? h.capture_state.toLowerCase() : ''
    const detectionState = typeof h.detection_state === 'string' ? h.detection_state.toLowerCase() : ''
    const sceneGuardState = typeof h.scene_guard_state === 'string' ? h.scene_guard_state.toLowerCase() : ''
    const hasConsecutiveFailures = typeof h.consecutive_failures === 'number' && h.consecutive_failures > 0

    if (h.connected === false || captureState === 'disconnected') {
      return h.error ? palette.unhealthy : palette.offline
    }
    if (h.is_stale === true || captureState === 'stale') {
      return palette.stale
    }
    if (
      detectionState === 'failed'
      || h.model_ready === false
      || Boolean(h.error)
      || Boolean(h.model_error)
      || hasConsecutiveFailures
    ) {
      return palette.unhealthy
    }
    if (
      h.scene_guard_usable === false
      || (sceneGuardState && !HEALTHY_SCENE_GUARD_STATES.has(sceneGuardState))
    ) {
      return palette.blocked
    }
    if (detectionState === 'blocked') {
      return palette.paused
    }
    if (h.degraded === true) {
      return palette.degraded
    }
    if (captureState === 'waiting' || detectionState === 'waiting') {
      return palette.warning
    }
    if (h.connected === true) {
      return palette.healthy
    }
  }

  if (props.connected) return palette.ok
  if (props.connected === false) return palette.offline
  return palette.unknown
})

const tooltip = computed(() => {
  const h = props.health
  const lines: string[] = [`健康度：${meta.value.label}`]
  if (h?.status) lines.push(`状态：${h.status}`)
  if (h?.capture_state) lines.push(`采集状态：${h.capture_state}`)
  if (h?.is_stale) lines.push('画面状态：停滞（超时未收到新帧）')
  if (h?.detection_state) {
    lines.push(`检测状态：${h.detection_state}${h.detection_reason ? ` (${h.detection_reason})` : ''}`)
  }
  if (h?.scene_guard_state || h?.scene_guard_usable === false) {
    lines.push(`场景安全门：${h.scene_guard_state || 'blocked'}${h.scene_guard_reason ? ` (${h.scene_guard_reason})` : ''}`)
  }
  if (h?.model_ready === false) {
    lines.push(`模型状态：未就绪${h.model_error ? ` (${h.model_error})` : ''}`)
  }
  if (typeof h?.consecutive_failures === 'number' && h.consecutive_failures > 0) {
    lines.push(`连续失败次数：${h.consecutive_failures}`)
  }
  if (typeof h?.reconnect_count === 'number' && h.reconnect_count > 0) {
    lines.push(`重连次数：${h.reconnect_count}`)
  }
  if (typeof h?.avg_latency_ms === 'number' && h.avg_latency_ms > 0) {
    lines.push(`平均延迟：${h.avg_latency_ms.toFixed(1)} ms`)
  }
  if (h?.error) {
    lines.push(`错误：${h.error}`)
  }
  if (h?.last_heartbeat) {
    lines.push(`最近心跳：${h.last_heartbeat}`)
  }
  if (h?.fps !== undefined && h?.fps !== null) {
    lines.push(`FPS：${h.fps}`)
  }
  const errs = h?.recent_errors
  if (Array.isArray(errs) && errs.length > 0) {
    lines.push('最近错误：')
    for (const e of errs.slice(0, 3)) lines.push(`  · ${e}`)
  }
  return lines.join('\n')
})
</script>

<template>
  <span class="health-badge" :title="tooltip">
    <span class="dot" :style="{ backgroundColor: meta.color }" />
    <span>{{ meta.label }}</span>
  </span>
</template>

<style scoped>
.health-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
}
.dot {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  flex-shrink: 0;
}
</style>
