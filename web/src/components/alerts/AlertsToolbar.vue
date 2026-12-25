<script setup lang="ts">
import { onBeforeUnmount } from 'vue'
import { Select } from 'ant-design-vue'
import { storeToRefs } from 'pinia'
import { useAlertStore } from '../../stores/useAlertStore'

defineOptions({ name: 'AlertsToolbar' })

const store = useAlertStore()
const {
  cameras,
  camerasLoading,
  camerasError,
  filters,
  totalAlerts,
  activeCount,
  resolvedCount,
} = storeToRefs(store)

let _filterTimer: ReturnType<typeof setTimeout> | null = null
function debouncedFetchData() {
  if (_filterTimer) clearTimeout(_filterTimer)
  _filterTimer = setTimeout(() => { void store.fetchAlerts({ offset: 0 }) }, 300)
}

onBeforeUnmount(() => {
  if (_filterTimer) clearTimeout(_filterTimer)
})

function setSeverity(value: string) {
  if (_filterTimer) {
    clearTimeout(_filterTimer)
    _filterTimer = null
  }
  filters.value.severity = value
  void store.fetchAlerts({ offset: 0 })
}

function buildExportParams(): string {
  const params = new URLSearchParams()
  if (filters.value.camera_id) params.set('camera_id', filters.value.camera_id)
  if (filters.value.severity) params.set('severity', filters.value.severity)
  return params.toString() ? '?' + params.toString() : ''
}

function handleExportCSV() {
  window.open(`/api/alerts/export-csv${buildExportParams()}`, '_blank')
}

function handleExportPDF() {
  window.open(`/api/alerts/export-pdf${buildExportParams()}`, '_blank')
}
</script>

<template>
  <div class="alerts-header">
    <div class="alerts-header-top">
      <div>
        <h2 class="alerts-title">告警中心</h2>
      </div>
      <div class="alerts-stats">
        <span>活跃 <b>{{ String(activeCount).padStart(2, '0') }}</b></span>
        <span>已解决 <b>{{ String(resolvedCount).padStart(2, '0') }}</b></span>
        <span>总计 <b>{{ String(totalAlerts).padStart(2, '0') }}</b></span>
      </div>
    </div>
    <div class="alerts-filters">
      <Select
        v-model:value="filters.camera_id"
        placeholder="全部摄像头"
        allow-clear
        size="small"
        style="width: 130px"
        :loading="camerasLoading"
        :status="camerasError ? 'error' : undefined"
        :aria-label="camerasError ? `摄像头筛选加载失败：${camerasError}` : '按摄像头筛选告警'"
        @change="debouncedFetchData"
      >
        <Select.Option v-for="cam in cameras" :key="cam.camera_id" :value="cam.camera_id">
          {{ cam.camera_id }}
        </Select.Option>
      </Select>
      <button
        v-if="camerasError"
        type="button"
        class="alerts-filter-retry"
        :title="camerasError"
        @click="store.fetchCameraOptions"
      >
        摄像头筛选加载失败，重试
      </button>
      <div class="alerts-chip-group">
        <button type="button" :class="['alerts-chip', { on: !filters.severity }]" :aria-pressed="!filters.severity" @click="setSeverity('')">全部</button>
        <button type="button" :class="['alerts-chip', { on: filters.severity === 'high' }]" :aria-pressed="filters.severity === 'high'" @click="setSeverity('high')">高</button>
        <button type="button" :class="['alerts-chip', { on: filters.severity === 'medium' }]" :aria-pressed="filters.severity === 'medium'" @click="setSeverity('medium')">中</button>
        <button type="button" :class="['alerts-chip', { on: filters.severity === 'low' }]" :aria-pressed="filters.severity === 'low'" @click="setSeverity('low')">低</button>
      </div>
      <div class="alerts-chip-group alerts-chip-group--end">
        <button type="button" class="alerts-chip alerts-chip--export" aria-label="导出当前筛选结果为 CSV" @click="handleExportCSV">CSV ↓</button>
        <button type="button" class="alerts-chip alerts-chip--export" aria-label="导出当前筛选结果为 PDF" @click="handleExportPDF">PDF ↓</button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.alerts-header {
  padding: 18px 20px 0;
  flex-shrink: 0;
  border-bottom: 1px solid var(--argus-border);
}
.alerts-header-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  margin-bottom: 14px;
}
.alerts-title {
  font-size: 22px;
  font-weight: 700;
  margin: 0;
  color: var(--argus-text);
}
.alerts-stats {
  display: flex;
  gap: 16px;
  font-size: 13px;
  color: var(--argus-text-muted);
}
.alerts-stats b {
  color: var(--argus-text);
  margin-left: 4px;
}

.alerts-filters {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 10px 0;
}
.alerts-chip-group {
  display: flex;
  gap: 4px;
}
.alerts-filter-retry {
  border: 0;
  padding: 3px 6px;
  background: transparent;
  color: var(--argus-danger, #dc2626);
  font-size: 12px;
  cursor: pointer;
  text-decoration: underline;
  text-underline-offset: 2px;
}
.alerts-filter-retry:focus-visible {
  outline: 2px solid var(--argus-focus-ring, #2563eb);
  outline-offset: 2px;
}
.alerts-chip-group--end {
  margin-left: auto;
}
.alerts-chip {
  padding: 4px 14px;
  border: 1px solid var(--argus-border);
  background: transparent;
  color: var(--argus-text-muted);
  font-size: 13px;
  cursor: pointer;
  transition: all .15s;
  border-radius: 4px;
}
.alerts-chip:hover {
  border-color: #3b82f6;
  color: var(--argus-text);
}
.alerts-chip.on {
  border-color: #3b82f6;
  color: #3b82f6;
  background: rgba(59, 130, 246, .08);
}
.alerts-chip--export {
  border-radius: 4px;
  background: var(--argus-card-bg-solid, rgba(255,255,255,0.6));
}
</style>
