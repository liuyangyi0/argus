<script setup lang="ts">
import { computed, onActivated, onBeforeUnmount, onDeactivated, onMounted, watch } from 'vue'
import { streamFallbackReasonLabel, useGo2RTC } from '../composables/useGo2RTC'
import SurfaceOverlay from './cameras/SurfaceOverlay.vue'

const props = defineProps<{
  cameraId: string
  online: boolean
}>()

const cameraIdRef = computed(() => props.cameraId)
const go2rtc = useGo2RTC(cameraIdRef)
const videoRef = go2rtc.videoRef
const mjpegRef = go2rtc.mjpegRef
const streamStatus = go2rtc.status
const activeMedia = computed(() => streamStatus.value === 'fallback' ? mjpegRef.value : videoRef.value)
const fallbackReason = go2rtc.fallbackReason
const fallbackDetail = computed(() => streamFallbackReasonLabel(fallbackReason.value))
const mjpegUrl = computed(() => (
  go2rtc.mjpegUrl?.value ?? `/api/cameras/${encodeURIComponent(props.cameraId)}/stream`
))
const mjpegExhausted = computed(() => go2rtc.mjpegExhausted?.value === true)

let startedCameraId: string | null = null

function syncStream() {
  if (props.online) {
    if (startedCameraId === props.cameraId && streamStatus.value !== 'idle' && streamStatus.value !== 'error') {
      return
    }
    startedCameraId = props.cameraId
    go2rtc.start()
  } else {
    startedCameraId = null
    go2rtc.stop()
  }
}

function stopStream() {
  startedCameraId = null
  go2rtc.stop()
}

function handleMjpegLoad() {
  go2rtc.handleMjpegLoad?.()
}

function handleMjpegError() {
  go2rtc.handleMjpegError?.()
}

function retryMjpeg() {
  if (go2rtc.retryMjpeg) {
    go2rtc.retryMjpeg()
  } else {
    startedCameraId = props.cameraId
    go2rtc.start()
  }
}

onMounted(syncStream)
onActivated(syncStream)
onDeactivated(stopStream)
onBeforeUnmount(stopStream)

watch([cameraIdRef, () => props.online], syncStream)
</script>

<template>
  <div class="feed-video">
    <video
      ref="videoRef"
      autoplay
      muted
      playsinline
      v-show="online && (streamStatus === 'playing' || streamStatus === 'connecting')"
      class="stream-media"
    />
    <img
      ref="mjpegRef"
      v-if="online && streamStatus === 'fallback'"
      :src="mjpegUrl"
      class="stream-media"
      :alt="cameraId"
      @load="handleMjpegLoad"
      @error="handleMjpegError"
    />
    <SurfaceOverlay
      v-if="online && (streamStatus === 'playing' || streamStatus === 'fallback')"
      :camera-id="cameraId"
      :media="activeMedia"
      fit="cover"
    />
    <div v-if="online && streamStatus === 'connecting'" class="stream-status">
      连接中...
    </div>
    <div v-if="online && streamStatus === 'fallback' && mjpegExhausted" class="stream-status" data-test="mjpeg-retry-overlay">
      <button type="button" class="retry-btn" @click.stop="retryMjpeg">视频流断开，点击重连</button>
    </div>
    <div
      v-if="online && streamStatus === 'fallback'"
      class="fallback-badge"
      role="status"
      :title="fallbackDetail"
    >
      MJPEG fallback · 非实时预览 · {{ fallbackDetail }}
    </div>
    <div v-else-if="!online" class="stream-status">
      OFFLINE
    </div>
  </div>
</template>

<style scoped>
.feed-video {
  --surface-top: 50px;
  --surface-left: 14px;
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  z-index: 1;
  background: #000;
}

.stream-media {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}

.stream-status {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  color: rgba(226, 232, 240, 0.72);
  font-size: 12px;
  background: rgba(0, 0, 0, 0.35);
}

.retry-btn {
  padding: 5px 10px;
  border-radius: 6px;
  border: 1px solid rgba(255, 255, 255, 0.35);
  background: rgba(15, 23, 42, 0.85);
  color: #fff;
  font-size: 12px;
  cursor: pointer;
}

.fallback-badge {
  position: absolute;
  left: 8px;
  bottom: 8px;
  padding: 3px 8px;
  border-radius: 4px;
  background: rgba(217, 119, 6, 0.92);
  color: #fff;
  font-size: 11px;
  font-weight: 700;
  pointer-events: none;
}
</style>
