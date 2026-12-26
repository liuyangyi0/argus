<script setup lang="ts">
import { computed, h, ref, onMounted, onUnmounted } from 'vue'
import {
  Card, Space, Button, Typography, Switch, Select, Input, InputNumber,
  Slider, Table, Tag, Modal, message, Popconfirm, Tooltip,
} from 'ant-design-vue'
import {
  ReloadOutlined, SaveOutlined, DeleteOutlined, UndoOutlined,
  SendOutlined, LockOutlined, PoweroffOutlined,
} from '@ant-design/icons-vue'
import {
  reloadConfig, saveConfig, createBackup,
  getAudioAlerts, updateAudioAlerts,
  getDetectionParams, updateDetectionParams,
  getNotifications, updateNotifications, testWebhook,
  restartCamera, clearLock,
  listBackups, restoreBackup, deleteBackup,
  type AudioAlertsUpdate, type BackupInfo,
} from '../../api'
import { getTasks } from '../../api/tasks'
import { getCameras } from '../../api/cameras'
import { useAuthStore } from '../../stores/useAuthStore'
import { extractErrorMessage } from '../../utils/error'
import { useConfigApplyToast } from '../../composables/useConfigApplyToast'
import type { CameraSummary } from '../../types/api'

const auth = useAuthStore()
const canEditConfig = computed(() => auth.hasRole(['admin', 'engineer']))
const canManageBackups = computed(() => auth.hasRole(['admin']))

// ── Config reload / save ──
const configLoading = ref(false)
const saveLoading = ref(false)

async function handleReloadConfig() {
  configLoading.value = true
  try {
    await reloadConfig()
    message.success('配置已重新加载')
    const tasks: Array<Promise<unknown>> = [loadAudioConfig(), loadCameras()]
    if (canEditConfig.value) {
      tasks.push(loadDetectionParams(), loadNotifications())
    }
    if (canManageBackups.value) {
      tasks.push(loadBackups())
    }
    await Promise.all(tasks)
  }
  catch (e) { message.error(extractErrorMessage(e, '重载失败')) }
  finally { configLoading.value = false }
}
async function handleSaveConfig() {
  saveLoading.value = true
  try { await saveConfig(); message.success('配置已保存至 YAML') }
  catch (e) { message.error(extractErrorMessage(e, '保存失败')) }
  finally { saveLoading.value = false }
}

// ── Audio alerts ──
const audioConfig = ref<AudioAlertsUpdate>({ low: {}, medium: {}, high: {} })
const audioLoading = ref(false)

async function loadAudioConfig() {
  audioLoading.value = true
  try {
    const res = await getAudioAlerts()
    if (res && typeof res === 'object') {
      const data = res as Record<string, Record<string, unknown>>
      audioConfig.value = {
        low: { ...(data.low || {}) },
        medium: { ...(data.medium || {}) },
        high: { ...(data.high || {}) },
      }
    }
  }
  catch { /* optional */ }
  finally { audioLoading.value = false }
}
async function saveAudioConfig() {
  try { await updateAudioAlerts(audioConfig.value); message.success('音频配置已保存') }
  catch (e) { message.error(extractErrorMessage(e, '保存失败')) }
}

// ── Detection params ──
const detectionParams = ref({
  anomaly_threshold: 0.7,
  sev_info: 0.5, sev_low: 0.7, sev_medium: 0.85, sev_high: 0.95,
})
const detectionLoading = ref(false)
const detectionLoadLoading = ref(false)
const detectionHydrated = ref(false)
const detectionLoadError = ref('')

// 痛点 9: per-section apply toast
const { notifyAll: notifyConfigApply } = useConfigApplyToast()

async function loadDetectionParams() {
  if (!canEditConfig.value) {
    detectionHydrated.value = false
    detectionLoadError.value = ''
    return
  }
  detectionLoadLoading.value = true
  detectionLoadError.value = ''
  try {
    const res = await getDetectionParams()
    detectionParams.value = {
      anomaly_threshold: res.anomaly_threshold,
      sev_info: res.sev_info,
      sev_low: res.sev_low,
      sev_medium: res.sev_medium,
      sev_high: res.sev_high,
    }
    detectionHydrated.value = true
  } catch (e) {
    detectionHydrated.value = false
    detectionLoadError.value = extractErrorMessage(e, '加载检测参数失败，已禁用保存以防覆盖服务器配置')
  } finally {
    detectionLoadLoading.value = false
  }
}

async function handleSaveDetection() {
  if (!canEditConfig.value || !detectionHydrated.value) return
  detectionLoading.value = true
  try {
    const res = await updateDetectionParams(detectionParams.value)
    notifyConfigApply(res || {})
    if (!res?.anomaly_threshold?.changed
        && !res?.severity?.changed
        && !res?.temporal?.changed
        && !res?.suppression?.changed) {
      // No knob actually changed — keep the old generic toast
      message.success(`检测参数已更新 (${res?.pipelines_updated ?? 0} 条流水线)`)
    }
  } catch (e) { message.error(extractErrorMessage(e, '更新失败')) }
  finally { detectionLoading.value = false }
}

// ── Webhook ──
const webhookConfig = ref({ webhook_enabled: false, webhook_url: '', webhook_timeout: 5 })
const webhookLoading = ref(false)
const webhookLoadLoading = ref(false)
const webhookHydrated = ref(false)
const webhookLoadError = ref('')
const webhookTestLoading = ref(false)

async function loadNotifications() {
  if (!canEditConfig.value) {
    webhookHydrated.value = false
    webhookLoadError.value = ''
    return
  }
  webhookLoadLoading.value = true
  webhookLoadError.value = ''
  try {
    const res = await getNotifications()
    webhookConfig.value = {
      webhook_enabled: Boolean(res.webhook_enabled),
      webhook_url: res.webhook_url ?? '',
      webhook_timeout: res.webhook_timeout ?? 5,
    }
    webhookHydrated.value = true
  } catch (e) {
    webhookHydrated.value = false
    webhookLoadError.value = extractErrorMessage(e, '加载 Webhook 配置失败，已禁用保存以防覆盖服务器配置')
  } finally {
    webhookLoadLoading.value = false
  }
}

async function handleSaveWebhook() {
  if (!canEditConfig.value || !webhookHydrated.value) return
  webhookLoading.value = true
  try { await updateNotifications(webhookConfig.value); message.success('Webhook 配置已保存') }
  catch (e) { message.error(extractErrorMessage(e, '保存失败')) }
  finally { webhookLoading.value = false }
}
async function handleTestWebhook() {
  webhookTestLoading.value = true
  try { await testWebhook(); message.success('测试消息已发送') }
  catch (e) { message.error(extractErrorMessage(e, '发送失败')) }
  finally { webhookTestLoading.value = false }
}

// ── Camera control ──
const cameras = ref<CameraSummary[]>([])
const cameraActionLoading = ref<Record<string, boolean>>({})

async function loadCameras() {
  try {
    const res = await getCameras()
    cameras.value = Array.isArray(res) ? res : res?.cameras ?? []
  } catch { /* optional */ }
}
async function handleRestartCamera(cameraId: string) {
  cameraActionLoading.value[cameraId] = true
  try { await restartCamera(cameraId); message.success(`${cameraId} 已重启`) }
  catch (e) { message.error(extractErrorMessage(e, '重启失败')) }
  finally { cameraActionLoading.value[cameraId] = false }
}
async function handleClearLock(cameraId: string) {
  try { await clearLock(cameraId); message.success(`${cameraId} 锁定已清除`) }
  catch (e) { message.error(extractErrorMessage(e, '清除失败')) }
}

const cameraColumns = [
  { title: '摄像头', dataIndex: 'camera_id', key: 'camera_id' },
  { title: '状态', dataIndex: 'connected', key: 'connected', width: 80 },
  { title: '操作', key: 'actions', width: 200 },
]

// ── Backup management ──
const backups = ref<BackupInfo[]>([])
const backupsLoading = ref(false)
const backupCreateLoading = ref(false)
const backupRestoreLoading = ref<string | null>(null)
const authDisabledHint = computed(() => auth.authEnabled === false)
let disposed = false
let backupPollTimer: ReturnType<typeof setTimeout> | null = null

const BACKUP_POLL_INTERVAL_MS = 500
const BACKUP_POLL_MAX_ATTEMPTS = 240

function clearBackupPollTimer() {
  if (backupPollTimer !== null) {
    clearTimeout(backupPollTimer)
    backupPollTimer = null
  }
}

function waitPollInterval(): Promise<void> {
  return new Promise((resolve) => {
    backupPollTimer = setTimeout(() => {
      backupPollTimer = null
      resolve()
    }, BACKUP_POLL_INTERVAL_MS)
  })
}

async function pollBackupTask(taskId: string): Promise<void> {
  let seen = false
  for (let attempt = 0; attempt < BACKUP_POLL_MAX_ATTEMPTS; attempt++) {
    if (disposed) return
    try {
      const res = await getTasks()
      if (disposed) return
      const task = (res?.tasks ?? []).find(item => item.task_id === taskId)
      if (task) {
        seen = true
        if (task.status === 'complete') {
          if (task.result && task.result.ok === false) {
            const errMsg = typeof task.result.error === 'string'
              ? task.result.error
              : (task.error || '备份失败')
            message.error(errMsg)
          } else {
            message.success('备份已创建')
            await loadBackups()
          }
          return
        }
        if (task.status === 'failed' || task.status === 'aborted') {
          message.error(task.error || task.message || '备份失败')
          return
        }
      } else if (seen) {
        // Task left active list after having been observed; refresh backup list to verify.
        await loadBackups()
        return
      }
    } catch {
      // Transient polling errors do not fail the backup prematurely; keep polling within budget.
    }
    if (attempt + 1 < BACKUP_POLL_MAX_ATTEMPTS) {
      await waitPollInterval()
    }
  }
  if (!disposed) {
    message.warning('备份任务仍在后台执行，请稍后刷新备份列表确认结果')
    await loadBackups()
  }
}

async function loadBackups() {
  if (!canManageBackups.value) {
    backups.value = []
    return
  }
  backupsLoading.value = true
  try {
    const res = await listBackups()
    backups.value = res?.backups ?? []
  } catch (e) {
    backups.value = []
    message.error(extractErrorMessage(e, '加载备份列表失败'))
  }
  finally { backupsLoading.value = false }
}
async function handleCreateBackup() {
  if (!canManageBackups.value || backupCreateLoading.value) return
  backupCreateLoading.value = true
  try {
    const res = await createBackup()
    if (res?.task_id) {
      await pollBackupTask(res.task_id)
    } else if (res && res.ok === false) {
      message.error(res.error || '备份失败')
    } else {
      message.success('备份已创建')
      await loadBackups()
    }
  }
  catch (e) { message.error(extractErrorMessage(e, '备份失败')) }
  finally { backupCreateLoading.value = false }
}
async function handleRestore(name: string) {
  if (!canManageBackups.value) return
  backupRestoreLoading.value = name
  try { await restoreBackup(name); message.success(`已从 ${name} 恢复，请重启 Argus 服务生效`) }
  catch (e) { message.error(extractErrorMessage(e, '恢复失败')) }
  finally { backupRestoreLoading.value = null }
}
function confirmRestore(name: string) {
  if (!canManageBackups.value) return
  Modal.confirm({
    title: '高危操作：确认恢复实时数据库？',
    content: () => h('div', [
      h('p', `即将从备份「${name}」恢复实时数据库与配置。`),
      h('p', { style: 'color: #cf1322; font-weight: 600' }, '警告：此操作将直接覆盖当前运行中的数据库，覆盖后不可撤销，且可能短暂中断实时告警写入；恢复完成后必须重启 Argus 服务。'),
      authDisabledHint.value
        ? h('p', { style: 'color: #d97706; font-size: 12px' }, '提示：当前系统处于无认证模式（auth.enabled=false），恢复数据库需要启用认证并使用个人管理员账号登录。')
        : null,
    ]),
    okText: '确认覆盖恢复',
    okType: 'danger',
    cancelText: '取消',
    onOk: () => handleRestore(name),
  })
}
async function handleDeleteBackup(name: string) {
  if (!canManageBackups.value) return
  try { await deleteBackup(name); message.success('备份已删除'); loadBackups() }
  catch (e) { message.error(extractErrorMessage(e, '删除失败')) }
}

const backupColumns = [
  { title: '创建时间', dataIndex: 'created', key: 'created' },
  { title: '大小', dataIndex: 'size_mb', key: 'size_mb', width: 100 },
  { title: '内容', key: 'content', width: 160 },
  { title: '操作', key: 'actions', width: 180 },
]

// ── Init ──
onMounted(() => {
  const tasks: Array<Promise<unknown>> = [loadAudioConfig(), loadCameras()]
  if (canEditConfig.value) {
    tasks.push(loadDetectionParams(), loadNotifications())
  }
  if (canManageBackups.value) {
    tasks.push(loadBackups())
  }
  void Promise.all(tasks)
})

onUnmounted(() => {
  disposed = true
  clearBackupPollTimer()
})
</script>

<template>
  <div>
    <!-- Config reload / save -->
    <Card title="系统配置" style="margin-bottom: 16px">
      <Space v-if="canEditConfig">
        <Button type="primary" :loading="configLoading" @click="handleReloadConfig">
          <template #icon><ReloadOutlined /></template>重新加载配置
        </Button>
        <Button :loading="saveLoading" @click="handleSaveConfig">
          <template #icon><SaveOutlined /></template>保存当前配置
        </Button>
      </Space>
      <p style="color: var(--ink-4); margin-top: 12px; font-size: 13px">
        重新加载: 从 configs/default.yaml 读取。保存: 将运行时配置写回 YAML。
      </p>
    </Card>

    <!-- Detection params -->
    <Card title="检测参数" style="margin-bottom: 16px">
      <div style="max-width: 500px">
        <div
          v-if="detectionLoadError"
          role="alert"
          data-test="detection-load-error"
          style="display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 12px; padding: 8px 12px; border: 1px solid #ffccc7; border-radius: 6px; color: #cf1322; font-size: 13px"
        >
          <span>{{ detectionLoadError }}</span>
          <Button size="small" :loading="detectionLoadLoading" @click="loadDetectionParams">重试</Button>
        </div>
        <div style="margin-bottom: 16px">
          <Typography.Text strong>异常阈值</Typography.Text>
          <Slider v-model:value="detectionParams.anomaly_threshold" :min="0.1" :max="0.99" :step="0.05" :disabled="!detectionHydrated" />
        </div>
        <Typography.Text strong style="margin-bottom: 8px; display: block">严重度阈值</Typography.Text>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 16px">
          <div><Typography.Text type="secondary">提示 (info)</Typography.Text>
            <InputNumber v-model:value="detectionParams.sev_info" :min="0.1" :max="0.99" :step="0.05" :disabled="!detectionHydrated" style="width: 100%" /></div>
          <div><Typography.Text type="secondary">低 (low)</Typography.Text>
            <InputNumber v-model:value="detectionParams.sev_low" :min="0.1" :max="0.99" :step="0.05" :disabled="!detectionHydrated" style="width: 100%" /></div>
          <div><Typography.Text type="secondary">中 (medium)</Typography.Text>
            <InputNumber v-model:value="detectionParams.sev_medium" :min="0.1" :max="0.99" :step="0.05" :disabled="!detectionHydrated" style="width: 100%" /></div>
          <div><Typography.Text type="secondary">高 (high)</Typography.Text>
            <InputNumber v-model:value="detectionParams.sev_high" :min="0.1" :max="0.99" :step="0.05" :disabled="!detectionHydrated" style="width: 100%" /></div>
        </div>
        <Button
          v-if="canEditConfig"
          type="primary"
          :loading="detectionLoading"
          :disabled="!detectionHydrated || detectionLoadLoading"
          @click="handleSaveDetection"
        >
          更新检测参数
        </Button>
      </div>
    </Card>

    <!-- Webhook notifications -->
    <Card title="Webhook 通知" style="margin-bottom: 16px">
      <div style="max-width: 500px">
        <div
          v-if="webhookLoadError"
          role="alert"
          data-test="webhook-load-error"
          style="display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 12px; padding: 8px 12px; border: 1px solid #ffccc7; border-radius: 6px; color: #cf1322; font-size: 13px"
        >
          <span>{{ webhookLoadError }}</span>
          <Button size="small" :loading="webhookLoadLoading" @click="loadNotifications">重试</Button>
        </div>
        <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 12px">
          <Typography.Text strong>启用 Webhook</Typography.Text>
          <Switch v-model:checked="webhookConfig.webhook_enabled" :disabled="!webhookHydrated" checked-children="开" un-checked-children="关" size="small" />
        </div>
        <template v-if="webhookConfig.webhook_enabled">
          <div style="margin-bottom: 8px">
            <Typography.Text type="secondary">URL</Typography.Text>
            <Input v-model:value="webhookConfig.webhook_url" :disabled="!webhookHydrated" placeholder="https://example.com/webhook" />
          </div>
          <div style="margin-bottom: 12px">
            <Typography.Text type="secondary">超时 (秒)</Typography.Text>
            <InputNumber v-model:value="webhookConfig.webhook_timeout" :min="1" :max="30" :disabled="!webhookHydrated" style="width: 100%" />
          </div>
        </template>
        <Space v-if="canEditConfig">
          <Button
            type="primary"
            :loading="webhookLoading"
            :disabled="!webhookHydrated || webhookLoadLoading"
            @click="handleSaveWebhook"
          >
            <template #icon><SaveOutlined /></template>保存
          </Button>
          <Button
            :loading="webhookTestLoading"
            :disabled="!webhookHydrated || !webhookConfig.webhook_enabled"
            @click="handleTestWebhook"
          >
            <template #icon><SendOutlined /></template>发送测试
          </Button>
        </Space>
      </div>
    </Card>

    <!-- Camera control -->
    <Card title="摄像头控制" style="margin-bottom: 16px">
      <Table :dataSource="cameras" :columns="cameraColumns" :pagination="false" size="small" rowKey="camera_id">
        <template #bodyCell="{ column, record }">
          <template v-if="column.key === 'connected'">
            <Tag :color="record.connected ? 'green' : 'red'">{{ record.connected ? '在线' : '离线' }}</Tag>
          </template>
          <template v-if="column.key === 'actions'">
            <Space v-if="canEditConfig" size="small">
              <Popconfirm title="确定重启该摄像头流水线？" @confirm="handleRestartCamera(record.camera_id)">
                <Button size="small" :loading="cameraActionLoading[record.camera_id]">
                  <template #icon><PoweroffOutlined /></template>重启
                </Button>
              </Popconfirm>
              <Tooltip title="清除异常区域锁定">
                <Button size="small" @click="handleClearLock(record.camera_id)">
                  <template #icon><LockOutlined /></template>解锁
                </Button>
              </Tooltip>
            </Space>
          </template>
        </template>
      </Table>
    </Card>

    <!-- Backup management -->
    <Card v-if="canManageBackups" title="数据备份" style="margin-bottom: 16px">
      <div
        v-if="authDisabledHint"
        data-test="backup-auth-disabled-hint"
        style="margin-bottom: 12px; padding: 8px 12px; border-radius: 6px; background: rgba(217, 119, 6, 0.08); border: 1px solid rgba(217, 119, 6, 0.25); color: #92400e; font-size: 12px"
      >
        当前以无认证模式运行（auth.enabled=false）；实时数据库恢复操作需要启用认证并使用个人管理员账号登录。
      </div>
      <div style="margin-bottom: 12px">
        <Button type="primary" :loading="backupCreateLoading" @click="handleCreateBackup">立即备份</Button>
        <Button style="margin-left: 8px" @click="loadBackups">
          <template #icon><ReloadOutlined /></template>刷新
        </Button>
      </div>
      <Table :dataSource="backups" :columns="backupColumns" :loading="backupsLoading" :pagination="false" size="small" rowKey="name">
        <template #bodyCell="{ column, record }">
          <template v-if="column.key === 'size_mb'">{{ record.size_mb }} MB</template>
          <template v-if="column.key === 'content'">
            <Space size="small">
              <Tag v-if="record.has_db" color="blue">数据库</Tag>
              <Tag v-if="record.has_configs" color="green">配置</Tag>
              <Tag v-if="record.has_models" color="orange">模型</Tag>
            </Space>
          </template>
          <template v-if="column.key === 'actions'">
            <Space v-if="canManageBackups" size="small">
              <Button
                size="small"
                type="primary"
                ghost
                data-test="backup-restore-btn"
                :loading="backupRestoreLoading === record.name"
                @click="confirmRestore(record.name)"
              >
                <template #icon><UndoOutlined /></template>恢复
              </Button>
              <Popconfirm title="确定删除此备份？不可撤销。" @confirm="handleDeleteBackup(record.name)">
                <Button size="small" danger><template #icon><DeleteOutlined /></template></Button>
              </Popconfirm>
            </Space>
          </template>
        </template>
      </Table>
    </Card>

    <!-- Audio alerts -->
    <Card title="告警音频配置" style="max-width: 600px">
      <div v-for="(sev, key) in { low: '低级 (LOW)', medium: '中级 (MEDIUM)', high: '高级 (HIGH)' }" :key="key" style="margin-bottom: 16px; padding: 12px; border: 0.5px solid var(--line-2); border-radius: 6px">
        <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 8px">
          <Typography.Text strong>{{ sev }}</Typography.Text>
          <Switch v-if="audioConfig[key]" v-model:checked="audioConfig[key].enabled" checked-children="开" un-checked-children="关" size="small" />
        </div>
        <Space v-if="audioConfig[key]?.enabled">
          <Select v-model:value="audioConfig[key].sound" style="width: 200px" placeholder="声音">
            <Select.Option value="beep_single">单声提示</Select.Option>
            <Select.Option value="beep_double">双声提示</Select.Option>
            <Select.Option value="beep_double_voice">双声 + 语音播报</Select.Option>
          </Select>
          <Input v-if="key === 'high'" v-model:value="audioConfig[key].voice_template" placeholder="语音模板, 如: {camera} 高级别告警" style="width: 250px" />
        </Space>
      </div>
      <Button v-if="canEditConfig" type="primary" @click="saveAudioConfig">保存音频配置</Button>
    </Card>
  </div>
</template>
