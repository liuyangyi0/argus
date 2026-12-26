<script setup lang="ts">
import { computed, onMounted, onUnmounted, onActivated, onDeactivated, watch, ref } from 'vue'
import { Badge, Typography, Tooltip } from 'ant-design-vue'
import {
  WarningOutlined,
  BellOutlined,
  CheckCircleOutlined,
} from '@ant-design/icons-vue'
import Sparkline from './Sparkline.vue'
import SurfaceOverlay from './cameras/SurfaceOverlay.vue'
import { streamFallbackReasonLabel, useGo2RTC } from '../composables/useGo2RTC'

export interface CameraTileData {
  camera_id: string
  name: string
  status: string
  model_version?: string
  fps?: number
  current_score: number
  score_sparkline: number[]
  alert_count_today: number
  active_alert: {
    alert_id: string;
    severity: string;
    anomaly_score?: number;
    timestamp?: number;
    created_at?: number;
    description?: string;
  } | null
  degradation: string | null
  model_backend?: string | null
  expected_model_backend?: string | null
  capture_status?: {
    degradation_reason?: string | null
    fast_motion?: {
      degradation_reason?: string | null
    } | null
  } | null
  frames_dropped?: number
  backpressured?: boolean
}

const props = defineProps<{
  camera: CameraTileData
  layout: '1x1' | '2x2' | '3x3' | 'focus-main' | 'focus-side'
}>()

const emit = defineEmits<{
  (e: 'dblclick', cameraId: string): void
  (e: 'alert-click', alertId: string): void
}>()

const borderStyle = computed(() => {
  if (props.camera.active_alert) {
    const sev = props.camera.active_alert.severity
    if (sev === 'high') return { border: '3px solid var(--red)', animation: 'pulse-red 2s ease-in-out infinite' }
    if (sev === 'medium') return { border: '2px solid var(--amber)' }
    return { border: '2px solid var(--amber)' }
  }
  if (props.camera.current_score > 0.5) return { border: '2px solid var(--amber)' }
  return { border: '1px solid var(--line-2)' }
})

const degradationTitle = computed(() => {
  const reason = props.camera.capture_status?.degradation_reason
    || props.camera.capture_status?.fast_motion?.degradation_reason
    || props.camera.degradation
  if (reason === 'model_backend_mismatch') {
    return `降级: 模型后端不符合要求（当前 ${props.camera.model_backend || '未知'}，期望 ${props.camera.expected_model_backend || 'auto'}）`
  }
  if (reason === 'model_fallback') return '降级: 主模型未加载或已回退'
  return reason ? `降级: ${reason}` : '降级'
})

const modelBackendWarning = computed(() => {
  const actual = props.camera.model_backend
  const expected = props.camera.expected_model_backend
  if (expected && expected !== 'auto' && actual !== expected) {
    return '模型后端不符合要求'
  }
  if (actual && ['ssim-fallback', 'none', 'disabled'].includes(actual)) {
    return '主模型未加载或已回退'
  }
  return ''
})

// go2rtc WebRTC/MSE player
const cameraIdRef = computed(() => props.camera.camera_id)
const dropWarning = computed(() => {
  const { status, frames_dropped: dropped, backpressured } = props.camera
  if (status !== 'online') return null
  if (dropped && dropped > 0) {
    const detail = backpressured ? '，当前检测队列已满' : ''
    return { label: `丢帧 ${dropped}`, title: `检测累计丢帧 ${dropped} 帧${detail}` }
  }
  return backpressured ? { label: '检测繁忙', title: '当前检测队列已满' } : null
})
const _go2rtc = useGo2RTC(cameraIdRef)
const videoRef = _go2rtc.videoRef
const mjpegRef = _go2rtc.mjpegRef
const streamStatus = _go2rtc.status
const activeMedia = computed(() => streamStatus.value === 'fallback' ? mjpegRef.value : videoRef.value)
const streamFallbackReason = _go2rtc.fallbackReason
const streamFallbackDetail = computed(() => streamFallbackReasonLabel(streamFallbackReason.value))
const { start, stop } = _go2rtc

// Legacy MJPEG fallback URL
const mjpegUrl = computed(() => `/api/cameras/${encodeURIComponent(props.camera.camera_id)}/stream`)

// Visibility & KeepAlive-based streaming: release budget when deactivated or scrolled out of view
const tileRef = ref<HTMLElement | null>(null)
const isActive = ref(true)
const isIntersecting = ref(false)
let observer: IntersectionObserver | null = null

function syncStream() {
  if (isActive.value && isIntersecting.value && props.camera.status === 'online') {
    if (streamStatus.value === 'idle' || streamStatus.value === 'error') {
      start()
    }
    return
  }
  stop()
}

onMounted(() => {
  if (tileRef.value && typeof IntersectionObserver !== 'undefined') {
    observer = new IntersectionObserver(
      ([entry]) => {
        isIntersecting.value = Boolean(entry?.isIntersecting)
        syncStream()
      },
      { threshold: 0.1 },
    )
    observer.observe(tileRef.value)
  } else {
    isIntersecting.value = true
    syncStream()
  }
})

watch(() => props.camera.status, (newStatus, oldStatus) => {
  if (newStatus === oldStatus) return
  syncStream()
})

watch(() => props.camera.camera_id, (newId, oldId) => {
  if (newId === oldId) return
  stop()
  if (isActive.value && isIntersecting.value && props.camera.status === 'online') {
    start()
  }
})

onUnmounted(() => {
  observer?.disconnect()
  observer = null
  stop()
})

// KeepAlive support: stop active streams completely when cached so StreamManager slots are freed.
onDeactivated(() => {
  isActive.value = false
  stop()
})

onActivated(() => {
  isActive.value = true
  syncStream()
})

function handleAlertBadgeClick(e: MouseEvent) {
  e.stopPropagation()
  if (props.camera.active_alert) {
    emit('alert-click', props.camera.active_alert.alert_id)
  }
}
</script>

<template>
  <div
    ref="tileRef"
    class="rounded-md overflow-hidden bg-bg flex flex-col h-full"
    :style="borderStyle"
    @dblclick="emit('dblclick', camera.camera_id)"
  >
    <!-- Header: 20px status bar -->
    <div class="flex items-center gap-1.5 px-2.5 py-0.5 bg-transparent shrink-0 min-h-[20px]">
      <Typography.Text strong class="text-xs flex-1 overflow-hidden text-ellipsis whitespace-nowrap">
        {{ camera.name || camera.camera_id }}
      </Typography.Text>
      <Typography.Text v-if="camera.model_version" type="secondary" class="text-[9px] shrink-0">
        {{ camera.model_version.slice(0, 8) }}
      </Typography.Text>
      <!-- Status icons cluster -->
      <div class="flex items-center gap-1 shrink-0">
        <!-- Online/offline -->
        <Tooltip :title="camera.status === 'online' ? '在线' : '离线'">
          <CheckCircleOutlined
            v-if="camera.status === 'online'"
            class="text-xs text-green-500"
          />
          <span v-else class="inline-block w-2 h-2 rounded-full bg-slate-500" />
        </Tooltip>
        <!-- Degradation warning -->
        <Tooltip v-if="camera.degradation" :title="degradationTitle">
          <WarningOutlined class="text-xs text-amber-500" />
        </Tooltip>
        <!-- Active alert -->
        <Tooltip v-if="camera.active_alert" :title="`活跃告警 (${camera.active_alert.severity})`">
          <BellOutlined
            class="text-xs cursor-pointer"
            :style="{
              color: camera.active_alert.severity === 'high' ? 'var(--red)' : 'var(--amber)',
            }"
            @click="handleAlertBadgeClick"
          />
        </Tooltip>
      </div>
    </div>

    <!-- Video stream -->
    <div class="flex-1 min-h-0 relative bg-black">
      <!-- WebRTC / MSE via go2rtc -->
      <video
        ref="videoRef"
        autoplay
        muted
        playsinline
        v-show="camera.status === 'online' && (streamStatus === 'playing' || streamStatus === 'connecting')"
        class="w-full h-full object-cover block"
      />
      <!-- MJPEG fallback -->
      <img
        ref="mjpegRef"
        v-if="camera.status === 'online' && streamStatus === 'fallback'"
        :src="mjpegUrl"
        class="w-full h-full object-cover block"
        :alt="camera.camera_id"
      />
      <SurfaceOverlay
        v-if="camera.status === 'online' && (streamStatus === 'playing' || streamStatus === 'fallback')"
        :camera-id="camera.camera_id"
        :media="activeMedia"
        style="--surface-top: 28px"
        fit="cover"
      />
      <!-- Offline state -->
      <div
        v-if="camera.status !== 'online'"
        class="w-full h-full flex items-center justify-center text-slate-600 text-[13px]"
      >
        {{ camera.degradation === 'rtsp_broken' ? '重连中...' : '离线' }}
      </div>
      <!-- Connecting indicator -->
      <div
        v-if="camera.status === 'online' && streamStatus === 'connecting'"
        class="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 text-slate-500 text-xs"
      >
        连接中...
      </div>
      <!-- Error state: stream failed -->
      <div
        v-if="camera.status === 'online' && streamStatus === 'error'"
        class="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 text-center text-red-500 text-xs cursor-pointer"
        @click.stop="start()"
      >
        <div class="mb-1">连接失败</div>
        <div class="text-[11px] text-slate-500">点击重试</div>
      </div>
      <!-- FPS label overlay -->
      <div
        v-if="camera.status === 'online'"
        class="absolute top-1 right-1 bg-black/60 px-1.5 py-px rounded-[3px] text-[10px] text-gray-400 pointer-events-none"
      >
        {{ camera.fps || '--' }} FPS
      </div>
      <!-- Backpressure warning badge -->
      <Tooltip v-if="dropWarning" :title="dropWarning.title" :trigger="['hover', 'focus']">
        <div
          tabindex="0" role="note" :aria-label="dropWarning.title"
          class="absolute top-1 left-1 px-1.5 py-px rounded-[3px] text-[11px] font-semibold tabular-nums text-white cursor-help"
          :class="camera.backpressured ? 'bg-red-800/95' : 'bg-amber-900/95'"
        >
          {{ dropWarning.label }}
        </div>
      </Tooltip>
      <div class="absolute bottom-1 left-1 flex flex-col gap-1 pointer-events-none">
        <div
          v-if="camera.status === 'online' && streamStatus === 'fallback'"
          class="px-1.5 py-px rounded-[3px] bg-amber-500/90 text-[10px] font-semibold text-white shadow"
          role="status"
          :title="streamFallbackDetail"
        >
          MJPEG fallback · 非实时预览 · {{ streamFallbackDetail }}
        </div>
        <div
          v-if="modelBackendWarning"
          class="px-1.5 py-px rounded-[3px] bg-red-500/90 text-[10px] font-semibold text-white shadow"
        >
          {{ modelBackendWarning }}
        </div>
      </div>
    </div>

    <!-- Footer: 28px status bar -->
    <div class="flex items-center gap-2 px-2.5 py-1 bg-transparent shrink-0 min-h-[28px]">
      <div class="flex-1 min-w-0">
        <Sparkline
          :data="camera.score_sparkline"
          :width="0"
          :height="22"
          :color="camera.current_score > 0.7 ? '#e5484d' : '#2563eb'"
          class="w-full"
        />
      </div>
      <Badge
        v-if="camera.alert_count_today > 0"
        :count="camera.alert_count_today"
        :number-style="{ backgroundColor: '#e5484d', fontSize: '10px', minWidth: '16px', height: '16px', lineHeight: '16px', padding: '0 4px', boxShadow: 'none' }"
        class="shrink-0"
      />
      <Typography.Text v-else type="secondary" class="text-[10px] shrink-0">
        0
      </Typography.Text>
    </div>
  </div>
</template>

<style scoped>
@keyframes pulse-red {
  0%, 100% { border-color: var(--red); }
  50% { border-color: #991b1b; }
}
</style>
