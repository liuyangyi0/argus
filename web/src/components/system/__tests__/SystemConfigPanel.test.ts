import { mount, flushPromises } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { message } from 'ant-design-vue'

import SystemConfigPanel from '../SystemConfigPanel.vue'
import { useAuthStore } from '../../../stores/useAuthStore'
import {
  createBackup,
  getAudioAlerts,
  getDetectionParams,
  getNotifications,
  listBackups,
  restoreBackup,
  updateDetectionParams,
  updateNotifications,
} from '../../../api'
import { getTasks } from '../../../api/tasks'
import { getCameras } from '../../../api/cameras'

const modalConfirm = vi.hoisted(() => vi.fn())

const antStubs = vi.hoisted(() => ({
  card: {
    props: ['title'],
    template: '<section class="ant-card"><h2>{{ title }}</h2><slot /></section>',
  },
  button: {
    props: ['type', 'loading', 'disabled'],
    emits: ['click'],
    template: '<button type="button" :disabled="disabled" @click="$emit(\'click\', $event)"><slot name="icon" /><slot /></button>',
  },
  inputNumber: {
    props: ['value', 'min', 'max', 'step', 'disabled'],
    emits: ['update:value'],
    template: '<input class="ant-input-number" type="number" :disabled="disabled" :value="value" @input="$emit(\'update:value\', Number($event.target.value))" />',
  },
  slider: {
    props: ['value', 'min', 'max', 'step', 'disabled'],
    emits: ['update:value'],
    template: '<input data-test="anomaly-slider" type="range" :disabled="disabled" :value="value" @input="$emit(\'update:value\', Number($event.target.value))" />',
  },
  table: {
    props: ['columns', 'dataSource'],
    template: '<div><slot v-for="record in dataSource" name="bodyCell" :record="record" :column="{ key: \'actions\' }" /></div>',
  },
  tag: {
    props: ['color'],
    template: '<span><slot /></span>',
  },
  typography: {
    Text: { template: '<span><slot /></span>' },
  },
  switch: {
    props: ['checked', 'disabled'],
    emits: ['update:checked'],
    template: '<button type="button" :disabled="disabled" @click="$emit(\'update:checked\', !checked)">{{ checked ? "开" : "关" }}</button>',
  },
  select: {
    Option: {
      props: ['value'],
      template: '<option :value="value"><slot /></option>',
    },
    props: ['value'],
    emits: ['update:value'],
    template: '<select :value="value" @change="$emit(\'update:value\', $event.target.value)"><slot /></select>',
  },
  input: {
    props: ['value', 'disabled'],
    emits: ['update:value'],
    template: '<input :disabled="disabled" :value="value" @input="$emit(\'update:value\', $event.target.value)" />',
  },
  space: { template: '<span><slot /></span>' },
  popconfirm: { template: '<span><slot /></span>' },
  tooltip: { template: '<span><slot /></span>' },
}))
let pinia: ReturnType<typeof createPinia>

vi.mock('../../../api', () => ({
  api: { get: vi.fn(), post: vi.fn() },
  reloadConfig: vi.fn(),
  saveConfig: vi.fn(),
  createBackup: vi.fn(),
  getAudioAlerts: vi.fn(),
  updateAudioAlerts: vi.fn(),
  getDetectionParams: vi.fn(),
  updateDetectionParams: vi.fn(),
  getNotifications: vi.fn(),
  updateNotifications: vi.fn(),
  testWebhook: vi.fn(),
  restartCamera: vi.fn(),
  clearLock: vi.fn(),
  listBackups: vi.fn(),
  restoreBackup: vi.fn(),
  deleteBackup: vi.fn(),
}))

vi.mock('../../../api/cameras', () => ({
  getCameras: vi.fn(),
}))

vi.mock('../../../api/tasks', () => ({
  getTasks: vi.fn(),
}))

vi.mock('ant-design-vue', () => ({
  Card: antStubs.card,
  Space: antStubs.space,
  Button: antStubs.button,
  Typography: antStubs.typography,
  Switch: antStubs.switch,
  Select: antStubs.select,
  Input: antStubs.input,
  InputNumber: antStubs.inputNumber,
  Slider: antStubs.slider,
  Table: antStubs.table,
  Tag: antStubs.tag,
  Popconfirm: antStubs.popconfirm,
  Tooltip: antStubs.tooltip,
  Modal: { confirm: modalConfirm },
  message: {
    success: vi.fn(),
    warning: vi.fn(),
    error: vi.fn(),
  },
}))

vi.mock('@ant-design/icons-vue', () => ({
  ReloadOutlined: { template: '<span />' },
  SaveOutlined: { template: '<span />' },
  DeleteOutlined: { template: '<span />' },
  UndoOutlined: { template: '<span />' },
  SendOutlined: { template: '<span />' },
  LockOutlined: { template: '<span />' },
  PoweroffOutlined: { template: '<span />' },
}))

describe('SystemConfigPanel detection params', () => {
  beforeEach(() => {
    pinia = createPinia()
    setActivePinia(pinia)
    useAuthStore().currentUser = { username: 'admin', role: 'admin' }
    vi.mocked(getAudioAlerts).mockReset()
    vi.mocked(getCameras).mockReset()
    vi.mocked(getDetectionParams).mockReset()
    vi.mocked(getNotifications).mockReset()
    vi.mocked(listBackups).mockReset()
    vi.mocked(createBackup).mockReset()
    vi.mocked(restoreBackup).mockReset()
    vi.mocked(getTasks).mockReset().mockResolvedValue({ tasks: [] })
    modalConfirm.mockReset()
    vi.mocked(updateDetectionParams).mockReset()
    vi.mocked(updateNotifications).mockReset()
    vi.mocked(message.success).mockReset()
    vi.mocked(message.warning).mockReset()
    vi.mocked(message.error).mockReset()

    vi.mocked(getAudioAlerts).mockResolvedValue({ low: {}, medium: {}, high: {} })
    vi.mocked(getCameras).mockResolvedValue({ cameras: [{ camera_id: 'dev_cam', connected: true }] } as any)
    vi.mocked(getDetectionParams).mockResolvedValue({
      anomaly_threshold: 0.72,
      sev_info: 0.4,
      sev_low: 0.6,
      sev_medium: 0.8,
      sev_high: 0.92,
      temp_gap: 10,
      temp_overlap: 0.3,
      supp_zone: 300,
      supp_cam: 60,
    })
    vi.mocked(getNotifications).mockResolvedValue({
      webhook_enabled: true,
      webhook_url: 'https://hooks.example.com/alerts',
      webhook_timeout: 12,
    })
    vi.mocked(listBackups).mockResolvedValue({ backups: [] })
  })

  it('submits changed detection thresholds and surfaces hot-reload feedback', async () => {
    vi.mocked(updateDetectionParams).mockResolvedValue({
      pipelines_updated: 1,
      anomaly_threshold: {
        changed: true,
        hot_reloaded: true,
        applied: 1,
        total: 1,
      },
      severity: {
        changed: true,
        hot_reloaded: false,
        applied: 0,
        total: 1,
      },
      temporal: { changed: false, hot_reloaded: false, applied: 0, total: 1 },
      suppression: { changed: false, hot_reloaded: false, applied: 0, total: 1 },
    } as any)

    const wrapper = mount(SystemConfigPanel, {
      global: { plugins: [pinia] },
    })
    await flushPromises()

    const inputs = wrapper.findAll('input.ant-input-number')
    await wrapper.find('[data-test="anomaly-slider"]').setValue(0.65)
    await inputs[0].setValue(0.25)
    await inputs[1].setValue(0.45)
    await inputs[2].setValue(0.75)
    await inputs[3].setValue(0.9)

    const saveButton = wrapper.findAll('button').find(button => button.text().includes('更新检测参数'))
    expect(saveButton).toBeTruthy()
    await saveButton!.trigger('click')
    await flushPromises()

    expect(updateDetectionParams).toHaveBeenCalledWith({
      anomaly_threshold: 0.65,
      sev_info: 0.25,
      sev_low: 0.45,
      sev_medium: 0.75,
      sev_high: 0.9,
    })
    expect(message.success).toHaveBeenCalledWith('异常阈值：✓ 已实时生效 (1/1)')
    expect(message.warning).toHaveBeenCalledWith('严重度阈值：⚠ 需要重启进程才生效')
  })

  it('allows engineers to edit config but keeps backup mutations admin-only', async () => {
    useAuthStore().currentUser = { username: 'engineer', role: 'engineer' }
    vi.mocked(listBackups).mockResolvedValue({
      backups: [
        {
          name: 'backup-20260525',
          created: '2026-05-25',
          size_mb: 1.2,
          has_db: true,
          has_configs: true,
          has_models: false,
        },
      ],
    })
    vi.mocked(updateDetectionParams).mockResolvedValue({
      pipelines_updated: 1,
      anomaly_threshold: { changed: false, hot_reloaded: false, applied: 0, total: 1 },
      severity: { changed: false, hot_reloaded: false, applied: 0, total: 1 },
      temporal: { changed: false, hot_reloaded: false, applied: 0, total: 1 },
      suppression: { changed: false, hot_reloaded: false, applied: 0, total: 1 },
    } as any)

    const wrapper = mount(SystemConfigPanel, {
      global: { plugins: [pinia] },
    })
    await flushPromises()

    expect(wrapper.text()).toContain('重新加载配置')
    expect(wrapper.text()).toContain('保存当前配置')
    expect(wrapper.text()).toContain('更新检测参数')
    expect(wrapper.text()).toContain('保存音频配置')
    expect(wrapper.text()).not.toContain('数据备份')
    expect(wrapper.text()).not.toContain('立即备份')
    expect(wrapper.text()).not.toContain('恢复')
    expect(listBackups).not.toHaveBeenCalled()

    const saveButton = wrapper.findAll('button').find(button => button.text().includes('更新检测参数'))
    expect(saveButton).toBeTruthy()
    await saveButton!.trigger('click')
    await flushPromises()

    expect(updateDetectionParams).toHaveBeenCalled()
  })

  it('hydrates server detection params and webhook config on mount', async () => {
    const wrapper = mount(SystemConfigPanel, {
      global: { plugins: [pinia] },
    })
    await flushPromises()

    expect(getDetectionParams).toHaveBeenCalledTimes(1)
    expect(getNotifications).toHaveBeenCalledTimes(1)
    expect(listBackups).toHaveBeenCalledTimes(1)

    expect((wrapper.get('[data-test="anomaly-slider"]').element as HTMLInputElement).value).toBe('0.72')
    const inputs = wrapper.findAll('input.ant-input-number')
    expect((inputs[0]!.element as HTMLInputElement).value).toBe('0.4')
    expect((inputs[1]!.element as HTMLInputElement).value).toBe('0.6')
    expect((inputs[2]!.element as HTMLInputElement).value).toBe('0.8')
    expect((inputs[3]!.element as HTMLInputElement).value).toBe('0.92')
    expect((inputs[4]!.element as HTMLInputElement).value).toBe('12')

    const textInputs = wrapper.findAll('input:not([type="number"]):not([type="range"])')
    expect((textInputs[0]!.element as HTMLInputElement).value).toBe('https://hooks.example.com/alerts')
  })

  it('disables saves and surfaces retry banners when config hydration fails, and reports backend save errors', async () => {
    vi.mocked(getDetectionParams).mockRejectedValueOnce(new Error('backend detection read error'))
    vi.mocked(getNotifications).mockRejectedValueOnce(new Error('backend webhook read error'))

    const wrapper = mount(SystemConfigPanel, {
      global: { plugins: [pinia] },
    })
    await flushPromises()

    expect(wrapper.get('[data-test="detection-load-error"]').text()).toContain('backend detection read error')
    expect(wrapper.get('[data-test="webhook-load-error"]').text()).toContain('backend webhook read error')

    const saveDetBtn = wrapper.findAll('button').find(b => b.text().includes('更新检测参数'))!
    const saveWebhookBtn = wrapper.findAll('button').find(b => b.text().trim() === '保存')!
    expect(saveDetBtn.attributes('disabled')).toBeDefined()
    expect(saveWebhookBtn.attributes('disabled')).toBeDefined()

    // Retry webhook hydration and verify backend error message surfaces on save failure
    vi.mocked(getNotifications).mockResolvedValueOnce({
      webhook_enabled: true,
      webhook_url: 'https://hooks.example.com/alerts',
      webhook_timeout: 8,
    })
    vi.mocked(updateNotifications).mockRejectedValueOnce(new Error('webhook_url 目标地址被安全策略拒绝'))

    await wrapper.get('[data-test="webhook-load-error"] button').trigger('click')
    await flushPromises()
    expect(wrapper.find('[data-test="webhook-load-error"]').exists()).toBe(false)
    expect(saveWebhookBtn.attributes('disabled')).toBeUndefined()

    await saveWebhookBtn.trigger('click')
    await flushPromises()
    expect(message.error).toHaveBeenCalledWith('webhook_url 目标地址被安全策略拒绝')
  })

  it('polls async backup task_id until completion or failure instead of toasting immediately', async () => {
    vi.useFakeTimers()
    vi.mocked(createBackup).mockResolvedValueOnce({ task_id: 'backup-task-1' })
    vi.mocked(getTasks)
      .mockResolvedValueOnce({
        tasks: [{ task_id: 'backup-task-1', task_type: 'backup_create', camera_id: null, status: 'running', progress: 40, message: 'running', error: null, result: null }],
      })
      .mockResolvedValueOnce({
        tasks: [{ task_id: 'backup-task-1', task_type: 'backup_create', camera_id: null, status: 'failed', progress: 100, message: 'failed', error: 'disk full', result: null }],
      })

    const wrapper = mount(SystemConfigPanel, { global: { plugins: [pinia] } })
    try {
      await flushPromises()
      const backupBtn = wrapper.findAll('button').find(b => b.text().includes('立即备份'))!
      await backupBtn.trigger('click')
      await flushPromises()

      // Must NOT toast success immediately when task is still running
      expect(message.success).not.toHaveBeenCalledWith('备份已创建')
      expect(message.error).not.toHaveBeenCalled()

      await vi.advanceTimersByTimeAsync(500)
      await flushPromises()

      expect(message.error).toHaveBeenCalledWith('disk full')
      expect(message.success).not.toHaveBeenCalledWith('备份已创建')
    } finally {
      wrapper.unmount()
      vi.useRealTimers()
    }
  })

  it('requires explicit pre-confirm warning modal before live database restore', async () => {
    useAuthStore().currentUser = { username: 'admin', role: 'admin', auth_enabled: false }
    vi.mocked(listBackups).mockResolvedValueOnce({
      backups: [
        { name: 'argus_backup_20260601_120000_001', created: '2026-06-01', size_mb: 2.5, has_db: true, has_configs: true, has_models: false },
      ],
    })
    vi.mocked(restoreBackup).mockResolvedValueOnce({})

    const wrapper = mount(SystemConfigPanel, { global: { plugins: [pinia] } })
    await flushPromises()

    expect(wrapper.find('[data-test="backup-auth-disabled-hint"]').exists()).toBe(true)

    const restoreBtn = wrapper.get('[data-test="backup-restore-btn"]')
    await restoreBtn.trigger('click')
    expect(restoreBackup).not.toHaveBeenCalled()
    expect(modalConfirm).toHaveBeenCalledTimes(1)

    const confirmOpts = modalConfirm.mock.calls[0]![0]
    expect(confirmOpts.title).toContain('确认恢复实时数据库')
    const contentWrapper = mount({ render: () => confirmOpts.content() })
    expect(contentWrapper.text()).toContain('直接覆盖当前运行中的数据库')
    expect(contentWrapper.text()).toContain('auth.enabled=false')

    await confirmOpts.onOk()
    await flushPromises()
    expect(restoreBackup).toHaveBeenCalledWith('argus_backup_20260601_120000_001')
    contentWrapper.unmount()
    wrapper.unmount()
  })
})
