<script setup lang="ts">
import { computed, onActivated, onDeactivated, ref, shallowRef, watch } from 'vue'
import { getCameraSurfaces, type CameraSurfaces, type SurfaceRegion } from '../../api/surfaces'

const props = defineProps<{
  cameraId: string
  fit: 'cover' | 'contain'
  media: HTMLVideoElement | HTMLImageElement | null
  controls?: HTMLElement
}>()

const active = ref(true)
const visible = ref(true)
const snapshot = shallowRef<CameraSurfaces | null>(null)
const mediaSize = shallowRef<[number, number] | null>(null)

onActivated(() => { active.value = true })
onDeactivated(() => { active.value = false })

// A camera switch, cached route or unmount must retire both the timer and
// any request that might still resolve after cancellation.
watch([() => props.cameraId, active], ([id, enabled], _, onCleanup) => {
  snapshot.value = null
  if (!id || !enabled) return
  const controller = new AbortController()
  let timer: ReturnType<typeof setTimeout> | undefined
  onCleanup(() => {
    controller.abort()
    clearTimeout(timer)
  })
  async function refresh() {
    let data: CameraSurfaces | null = null
    try {
      data = await getCameraSurfaces(id, controller.signal)
    } catch {
      // The preview stays usable when surface discovery is unavailable.
    }
    if (controller.signal.aborted) return
    snapshot.value = data?.camera_id === id ? data : null
    const state = snapshot.value?.state
    const interval = state === 'collecting' || state === 'candidate' ? 5000 : 30000
    timer = setTimeout(refresh, interval)
  }
  void refresh()
}, { immediate: true, flush: 'sync' })

watch(() => props.media, (media, _, onCleanup) => {
  mediaSize.value = null
  if (!media) return
  function measure() {
    if (!media) return
    const [w, h] = media instanceof HTMLVideoElement
      ? [media.videoWidth, media.videoHeight]
      : [media.naturalWidth, media.naturalHeight]
    mediaSize.value = w && h ? [w, h] : null
  }
  measure()
  const events = ['loadedmetadata', 'resize', 'load', 'emptied']
  for (const event of events) media.addEventListener(event, measure)
  onCleanup(() => {
    for (const event of events) media.removeEventListener(event, measure)
  })
}, { immediate: true })

function validRegion(region: SurfaceRegion) {
  return region && typeof region.id === 'string' && region.id.length > 0
    && (region.material === 'glass' || region.material === 'water')
    && Array.isArray(region.polygon) && region.polygon.length >= 3
    && region.polygon.every(point => Array.isArray(point) && point.length === 2
      && point.every(n => Number.isFinite(n) && n >= 0 && n <= 1))
}

const candidate = computed(() => snapshot.value?.state === 'candidate')
const size = computed(() => {
  const dims = mediaSize.value ?? snapshot.value?.reference_size
  return Array.isArray(dims) && dims.length === 2 && dims.every(n => Number.isFinite(n) && n > 0)
    ? dims : null
})
const regions = computed(() => {
  const data = snapshot.value
  if (!data || (!candidate.value && data.state !== 'confirmed') || !Array.isArray(data.regions)) return []
  return data.regions.filter(validRegion)
})
const label = computed(() => {
  const glass = regions.value.filter(r => r.material === 'glass').length
  const water = regions.value.length - glass
  const counts = [glass && `玻璃 ${glass}`, water && `水面 ${water}`].filter(Boolean).join(' · ')
  const carried = regions.value.filter(r => r.carried).length
  return `${counts} · ${candidate.value ? '自动候选' : '已确认'}${carried ? ' · 暂留 ' + carried : ''}`
})
const polygons = computed(() => {
  if (!size.value) return []
  const [width, height] = size.value
  return regions.value.map(r => ({
    id: r.id,
    material: r.material,
    carried: r.carried,
    points: r.polygon.map(([x, y]) => `${x * width},${y * height}`).join(' '),
  }))
})
</script>

<template>
  <div
    v-if="(polygons.length && size) || snapshot?.state === 'collecting'"
    class="surface-overlay"
    :class="{ candidate }"
    data-test="surface-overlay"
  >
    <svg
      v-if="visible && size && polygons.length"
      aria-hidden="true"
      :viewBox="`0 0 ${size[0]} ${size[1]}`"
      :preserveAspectRatio="fit === 'cover' ? 'xMidYMid slice' : 'xMidYMid meet'"
    >
      <polygon
        v-for="region in polygons"
        :key="region.id"
        :class="[`surface-${region.material}`, { carried: region.carried }]"
        :points="region.points"
        vector-effect="non-scaling-stroke"
      />
    </svg>
    <!-- In the editor, keep every point on the image available for drawing. -->
    <Teleport :disabled="!controls" :to="controls ?? 'body'">
      <span v-if="snapshot?.state === 'collecting'" class="surface-status" :class="{ inline: controls }">
        材质识别中
      </span>
      <button
        v-else
        type="button"
        class="surface-toggle"
        :class="{ inline: controls, candidate }"
        :aria-pressed="visible"
        :aria-label="`显示材质区域，${label}`"
        :title="`${visible ? '隐藏' : '显示'}材质区域，仅切换预览，不影响检测`"
        @click.stop="visible = !visible"
        @dblclick.stop
      >
        <span class="marker" aria-hidden="true" />
        {{ visible ? label : '显示材质区域' }}
      </button>
    </Teleport>
  </div>
</template>

<style scoped>
.surface-overlay, .surface-overlay svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  overflow: hidden;
  pointer-events: none;
}
.surface-overlay polygon {
  fill: currentColor;
  fill-opacity: .09;
  stroke: currentColor;
  stroke-width: 2;
  stroke-linejoin: round;
}
.surface-overlay .surface-glass { color: #5eead4; }
.surface-overlay .surface-water { color: #7dd3fc; }
.candidate polygon { stroke-dasharray: 6 4; }
.candidate polygon.carried { stroke-dasharray: 2 5; opacity: .65; }
.surface-status, .surface-toggle {
  position: absolute;
  top: var(--surface-top, 10px);
  left: var(--surface-left, 10px);
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: 1px solid rgb(255 255 255 / 25%);
  background: rgb(10 24 38 / 82%);
  border-radius: 6px;
  color: #fff;
  font-family: inherit;
  font-size: 12px;
  font-weight: 500;
  line-height: 1.4;
  padding: 5px 9px;
  pointer-events: none;
}
.surface-toggle { cursor: pointer; pointer-events: auto; }
.surface-toggle.inline, .surface-status.inline { position: static; padding: 3px 8px; }
.surface-toggle:hover, .surface-toggle:focus-visible { background: #0b2538; border-color: #fff; }
.marker { width: 10px; height: 10px; box-sizing: border-box; border: 2px solid #5eead4; }
.candidate .marker { border-style: dashed; }
[aria-pressed="false"] .marker { border-color: #cbd5e1; opacity: .7; }
</style>
