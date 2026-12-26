<template>
  <div class="zone-editor">
    <div class="editor-canvas-wrapper" :style="{ aspectRatio: `${canvasWidth} / ${canvasHeight}` }">
      <!-- Background image -->
      <img
        v-if="imageSrc && !imageError"
        ref="preview"
        :src="imageSrc"
        class="editor-bg"
        draggable="false"
        @load="onImageLoad"
        @error="onImageError"
      />
      <div v-else class="editor-placeholder" data-test="zone-editor-placeholder">
        {{ imageError ? '暂无实时快照（摄像头已停止或离线），仍可直接编辑并保存区域' : '摄像头快照加载中...' }}
      </div>

      <!-- SVG overlay for zones -->
      <svg
        class="editor-svg"
        :viewBox="`0 0 ${canvasWidth} ${canvasHeight}`"
        preserveAspectRatio="xMidYMid meet"
      >
        <!-- Existing zones -->
        <g v-for="(zone, zIdx) in zones" :key="zone.zone_id">
          <polygon
            :points="polygonPoints(zone.vertices)"
            :fill="zoneFill(zone)"
            :stroke="zoneStroke(zone)"
            stroke-width="2"
            :opacity="zone === selectedZone ? 0.5 : 0.3"
            style="cursor: pointer"
            @click="selectZone(zone)"
          />
          <!-- Draggable vertices -->
          <circle
            v-for="(v, vIdx) in zone.vertices"
            :key="vIdx"
            :cx="v.x"
            :cy="v.y"
            r="6"
            :fill="zoneStroke(zone)"
            stroke="#fff"
            stroke-width="1.5"
            style="cursor: grab"
            @mousedown.stop="startDragVertex(zIdx, vIdx, $event)"
          />
          <!-- Label -->
          <text
            :x="centroid(zone.vertices).x"
            :y="centroid(zone.vertices).y"
            fill="#fff"
            font-size="12"
            text-anchor="middle"
            dominant-baseline="middle"
            style="pointer-events: none"
          >
            {{ zone.zone_id }}
          </text>
        </g>

        <!-- Drawing new polygon -->
        <g v-if="drawingVertices.length > 0">
          <polyline
            :points="polygonPoints(drawingVertices)"
            fill="none"
            stroke="#3b82f6"
            stroke-width="2"
            stroke-dasharray="5,3"
          />
          <circle
            v-for="(v, i) in drawingVertices"
            :key="i"
            :cx="v.x"
            :cy="v.y"
            r="5"
            fill="#3b82f6"
            stroke="#fff"
            stroke-width="1"
          />
        </g>
      </svg>

      <!-- Read-only material hints never become include/exclude zones. -->
      <SurfaceOverlay
        v-if="cameraId && imageSrc && controls"
        :camera-id="cameraId"
        :media="preview"
        :controls="controls"
        fit="contain"
      />

      <!-- Click handler for adding vertices -->
      <div
        v-if="isDrawing"
        class="editor-click-area"
        @click="addVertex($event)"
        @dblclick="finishDrawing"
        @contextmenu.prevent="finishDrawing"
      />
    </div>

    <!-- Controls -->
    <div class="editor-controls">
      <div ref="controls" style="display: flex; gap: 16px; align-items: flex-start; flex-wrap: wrap;">
        <a-space>
          <a-button
            :type="isDrawing ? 'primary' : 'default'"
            size="small"
            @click="toggleDrawing"
          >
            {{ isDrawing ? '完成绘制 (双击)' : '添加区域' }}
          </a-button>
          <a-select v-model:value="newZoneType" size="small" style="width: 90px">
            <a-select-option value="include">包含区</a-select-option>
            <a-select-option value="exclude">排除区</a-select-option>
          </a-select>
          <a-button
            v-if="selectedZone"
            size="small"
            danger
            @click="deleteSelected"
          >
            删除选中
          </a-button>
        </a-space>

        <!-- Zone list -->
        <div class="zone-list" style="display:flex; flex-wrap:wrap; gap:8px;">
          <div
            v-for="zone in zones"
            :key="zone.zone_id"
            class="zone-item"
            :class="{ active: zone === selectedZone }"
            @click="selectZone(zone)"
          >
            <span class="zone-dot" :style="{ background: zoneStroke(zone) }" />
            <span>{{ zone.zone_id }}</span>
            <a-tag :color="zone.zone_type === 'include' ? 'blue' : 'orange'" size="small" style="margin-left: 6px">
              {{ zone.zone_type === 'include' ? '包含' : '排除' }}
            </a-tag>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import type { CameraZone as Zone, ZoneVertex as Vertex } from '../types/api'
import SurfaceOverlay from './cameras/SurfaceOverlay.vue'

const preview = ref<HTMLImageElement | null>(null)
const controls = ref<HTMLElement | null>(null)

const props = withDefaults(defineProps<{
  modelValue: Zone[]
  imageSrc?: string
  cameraId?: string
  width?: number
  height?: number
}>(), {
  width: 640,
  height: 480,
})

const emit = defineEmits<{
  (e: 'update:modelValue', zones: Zone[]): void
  (e: 'image-load', size: { width: number; height: number }): void
}>()

const naturalSize = ref<{ width: number; height: number } | null>(null)
const imageError = ref(false)
const canvasWidth = computed(() => naturalSize.value?.width || props.width || 640)
const canvasHeight = computed(() => naturalSize.value?.height || props.height || 480)

function toVertexList(zone: Zone): Vertex[] {
  if (Array.isArray(zone.vertices)) {
    return zone.vertices
      .filter((v): v is Vertex => Boolean(v) && typeof v === 'object')
      .map(v => ({
        x: Math.round(Number(v.x ?? 0)),
        y: Math.round(Number(v.y ?? 0)),
      }))
  }
  const rawPolygon = (zone as Record<string, unknown>).polygon
  if (Array.isArray(rawPolygon)) {
    return rawPolygon
      .map((pt): Vertex | null => {
        if (Array.isArray(pt) && pt.length >= 2) {
          return { x: Math.round(Number(pt[0])), y: Math.round(Number(pt[1])) }
        }
        if (pt && typeof pt === 'object' && 'x' in pt && 'y' in pt) {
          const obj = pt as { x: unknown; y: unknown }
          return { x: Math.round(Number(obj.x)), y: Math.round(Number(obj.y)) }
        }
        return null
      })
      .filter((v): v is Vertex => v !== null && Number.isFinite(v.x) && Number.isFinite(v.y))
  }
  return []
}

function cloneZone(zone: Zone): Zone {
  return {
    ...zone,
    zone_type: zone.zone_type === 'exclude' ? 'exclude' : 'include',
    vertices: toVertexList(zone),
  }
}

const zones = ref<Zone[]>((props.modelValue ?? []).map(cloneZone))
const selectedZone = ref<Zone | null>(null)
const isDrawing = ref(false)
const drawingVertices = ref<Vertex[]>([])
const newZoneType = ref<'include' | 'exclude'>('include')

// Drag state
let dragZoneIdx = -1
let dragVertexIdx = -1
let dragStartX = 0
let dragStartY = 0
let dragOriginX = 0
let dragOriginY = 0
let dragScaleX = 1
let dragScaleY = 1

function onImageLoad() {
  imageError.value = false
  const img = preview.value
  if (img && img.naturalWidth > 0 && img.naturalHeight > 0) {
    const size = { width: img.naturalWidth, height: img.naturalHeight }
    naturalSize.value = size
    emit('image-load', size)
  }
}

function onImageError() {
  imageError.value = true
}

watch(() => props.imageSrc, () => {
  naturalSize.value = null
  imageError.value = false
})

onMounted(() => {
  if (preview.value?.complete && preview.value.naturalWidth > 0) {
    onImageLoad()
  }
})

watch(
  () => props.modelValue,
  (next) => {
    if (dragZoneIdx >= 0) return
    zones.value = (next ?? []).map(cloneZone)
    if (selectedZone.value) {
      selectedZone.value = zones.value.find(z => z.zone_id === selectedZone.value?.zone_id) ?? null
    }
  },
  { deep: true },
)

function getContentRect(rect: DOMRect) {
  const w = canvasWidth.value
  const h = canvasHeight.value
  if (!rect.width || !rect.height || !w || !h) {
    return { left: rect.left, top: rect.top, width: rect.width || 1, height: rect.height || 1 }
  }
  const containerAspect = rect.width / rect.height
  const contentAspect = w / h
  if (containerAspect > contentAspect) {
    const renderedHeight = rect.height
    const renderedWidth = renderedHeight * contentAspect
    const offsetX = (rect.width - renderedWidth) / 2
    return { left: rect.left + offsetX, top: rect.top, width: renderedWidth, height: renderedHeight }
  }
  const renderedWidth = rect.width
  const renderedHeight = renderedWidth / contentAspect
  const offsetY = (rect.height - renderedHeight) / 2
  return { left: rect.left, top: rect.top + offsetY, width: renderedWidth, height: renderedHeight }
}

function polygonPoints(vertices: Vertex[]) {
  return (vertices ?? []).map(v => `${v.x},${v.y}`).join(' ')
}

function centroid(vertices: Vertex[]) {
  const list = vertices ?? []
  const n = list.length || 1
  return {
    x: list.reduce((s, v) => s + v.x, 0) / n,
    y: list.reduce((s, v) => s + v.y, 0) / n,
  }
}

function zoneFill(zone: Zone) {
  return zone.zone_type === 'include' ? '#3b82f6' : '#f59e0b'
}
function zoneStroke(zone: Zone) {
  return zone.zone_type === 'include' ? '#60a5fa' : '#fbbf24'
}

function selectZone(zone: Zone) {
  selectedZone.value = zone === selectedZone.value ? null : zone
}

function toggleDrawing() {
  if (isDrawing.value) {
    finishDrawing()
  } else {
    isDrawing.value = true
    drawingVertices.value = []
    selectedZone.value = null
  }
}

function addVertex(e: MouseEvent) {
  if (e.detail > 1) return
  const el = e.currentTarget as HTMLElement | null ?? (e.target as HTMLElement)
  const content = getContentRect(el.getBoundingClientRect())
  const x = Math.max(0, Math.min(canvasWidth.value, Math.round(((e.clientX - content.left) / content.width) * canvasWidth.value)))
  const y = Math.max(0, Math.min(canvasHeight.value, Math.round(((e.clientY - content.top) / content.height) * canvasHeight.value)))
  drawingVertices.value.push({ x, y })
}

function deduplicateTrailingVertices(vertices: Vertex[]): Vertex[] {
  const deduped: Vertex[] = []
  for (const v of vertices) {
    const prev = deduped[deduped.length - 1]
    if (!prev || prev.x !== v.x || prev.y !== v.y) {
      deduped.push({ x: Math.round(v.x), y: Math.round(v.y) })
    }
  }
  while (
    deduped.length > 1
    && deduped[0].x === deduped[deduped.length - 1].x
    && deduped[0].y === deduped[deduped.length - 1].y
  ) {
    deduped.pop()
  }
  return deduped
}

function finishDrawing() {
  const cleaned = deduplicateTrailingVertices(drawingVertices.value)
  if (cleaned.length >= 3) {
    const newZone: Zone = {
      zone_id: `zone_${Date.now().toString(36)}`,
      zone_type: newZoneType.value,
      vertices: cleaned,
    }
    zones.value.push(newZone)
    emit('update:modelValue', zones.value.map(cloneZone))
  }
  drawingVertices.value = []
  isDrawing.value = false
}

function deleteSelected() {
  if (!selectedZone.value) return
  zones.value = zones.value.filter(z => z !== selectedZone.value)
  selectedZone.value = null
  emit('update:modelValue', zones.value.map(cloneZone))
}

function startDragVertex(zIdx: number, vIdx: number, e: MouseEvent) {
  const zone = zones.value[zIdx]
  const vertex = zone?.vertices?.[vIdx]
  if (!vertex) return

  const svg = (e.target as HTMLElement).closest('svg')
  if (svg) {
    const content = getContentRect(svg.getBoundingClientRect())
    dragScaleX = canvasWidth.value / content.width
    dragScaleY = canvasHeight.value / content.height
  } else {
    dragScaleX = 1
    dragScaleY = 1
  }

  dragZoneIdx = zIdx
  dragVertexIdx = vIdx
  dragStartX = e.clientX
  dragStartY = e.clientY
  dragOriginX = vertex.x
  dragOriginY = vertex.y
  document.addEventListener('mousemove', onDragVertex)
  document.addEventListener('mouseup', stopDragVertex)
}

function onDragVertex(e: MouseEvent) {
  if (dragZoneIdx < 0) return
  const v = zones.value[dragZoneIdx]?.vertices?.[dragVertexIdx]
  if (!v) return
  const dx = (e.clientX - dragStartX) * dragScaleX
  const dy = (e.clientY - dragStartY) * dragScaleY
  v.x = Math.max(0, Math.min(canvasWidth.value, Math.round(dragOriginX + dx)))
  v.y = Math.max(0, Math.min(canvasHeight.value, Math.round(dragOriginY + dy)))
}

function stopDragVertex() {
  if (dragZoneIdx < 0) return
  dragZoneIdx = -1
  dragVertexIdx = -1
  document.removeEventListener('mousemove', onDragVertex)
  document.removeEventListener('mouseup', stopDragVertex)
  emit('update:modelValue', zones.value.map(cloneZone))
}

onUnmounted(() => {
  document.removeEventListener('mousemove', onDragVertex)
  document.removeEventListener('mouseup', stopDragVertex)
})
</script>

<style scoped>
.zone-editor {
  display: flex;
  flex-direction: column;
  gap: 16px;
  flex: 1;
  min-height: 0;
}
.editor-canvas-wrapper {
  position: relative;
  background: #000;
  border-radius: 8px;
  overflow: hidden;
  box-shadow: 0 4px 20px rgba(0,0,0,.15);
  flex: 1;
  min-height: 0;
  min-width: 0;
  max-width: 100%;
  max-height: 100%;
  margin: 0 auto;
  display: flex;
}
.editor-bg {
  width: 100%;
  height: 100%;
  object-fit: contain;
  pointer-events: none;
}
.editor-placeholder {
  width: 100%;
  height: 100%;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #6b7280;
  font-size: 14px;
}
.editor-svg {
  position: absolute;
  top: 0; left: 0;
  width: 100%;
  height: 100%;
}
.editor-click-area {
  position: absolute;
  top: 0; left: 0;
  width: 100%;
  height: 100%;
  cursor: crosshair;
  z-index: 5;
}
.editor-controls {
  flex-shrink: 0;
  width: 100%;
}
.zone-list {
  margin-top: 0;
}
.zone-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 6px 12px;
  border-radius: 6px;
  cursor: pointer;
  font-size: 12.5px;
  color: var(--ink-2);
  margin-bottom: 0px;
  background: var(--glass);
  border: 1px solid var(--line-2);
  transition: all .2s;
}
.zone-item:hover { background: #fff; border-color: rgba(37,99,235,.2); }
.zone-item.active { background: #fff; border-color: #3b82f6; box-shadow: 0 2px 8px rgba(37,99,235,.15); font-weight: 600; }
.zone-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  flex-shrink: 0;
}

:global(.light-theme) .editor-canvas-wrapper { background: #f1f5f9; }
:global(.light-theme) .zone-item { color: #111827; }
:global(.light-theme) .zone-item:hover { background: #f1f5f9; }
:global(.light-theme) .zone-item.active { background: #e2e8f0; }

@media (max-width: 768px) {
  .zone-editor { flex-direction: column; }
  .editor-canvas-wrapper { width: 100% !important; height: auto !important; aspect-ratio: 4/3; }
}
</style>
