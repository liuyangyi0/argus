import { mount, flushPromises } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { message, Modal } from 'ant-design-vue'

import BaselineTable from '../BaselineTable.vue'
import BaselineVersionDrawer from '../BaselineVersionDrawer.vue'
import { useBaselineStore } from '../../../stores/useBaselineStore'
import { useAuthStore } from '../../../stores/useAuthStore'
import {
  getBaselines,
  getBaselineVersions,
  verifyBaseline,
  optimizeBaseline,
  previewOptimize,
} from '../../../api'

const modalConfirm = vi.hoisted(() => vi.fn())

vi.mock('../../../api', () => ({
  getBaselines: vi.fn(),
  getBaselineVersions: vi.fn(),
  getCameraGroups: vi.fn().mockResolvedValue({ groups: [] }),
  verifyBaseline: vi.fn(),
  activateBaseline: vi.fn(),
  retireBaseline: vi.fn(),
  deleteBaselineVersion: vi.fn(),
  mergeGroupBaseline: vi.fn(),
  mergeFalsePositives: vi.fn(),
  optimizeBaseline: vi.fn(),
  previewOptimize: vi.fn(),
}))

vi.mock('../BaselineImagesPanel.vue', () => ({
  default: { template: '<div data-test="images-panel" />' },
}))

vi.mock('@ant-design/icons-vue', () => ({
  ReloadOutlined: { template: '<span />' },
  PlayCircleOutlined: { template: '<span />' },
  ExperimentOutlined: { template: '<span />' },
  SafetyCertificateOutlined: { template: '<span />' },
  MergeCellsOutlined: { template: '<span />' },
  DeleteOutlined: { template: '<span />' },
  TeamOutlined: { template: '<span />' },
}))

vi.mock('ant-design-vue', () => ({
  Card: { template: '<section><slot name="title" /><slot /></section>' },
  Drawer: {
    props: ['open', 'title'],
    template: '<section v-if="open"><h2>{{ title }}</h2><slot /></section>',
  },
  Table: {
    props: ['columns', 'dataSource'],
    template: `
      <div>
        <div v-for="record in dataSource" :key="record.version" class="table-row" :data-version="record.version">
          <div v-for="column in columns" :key="column.key" :data-col="column.key">
            <slot name="bodyCell" :column="column" :record="record" />
          </div>
        </div>
      </div>
    `,
  },
  Tag: { props: ['color'], template: '<span class="ant-tag"><slot /></span>' },
  Button: {
    props: ['disabled', 'loading', 'danger', 'type', 'size'],
    emits: ['click'],
    template: '<button type="button" :disabled="disabled" @click="$emit(\'click\', $event)"><slot name="icon" /><slot /></button>',
  },
  Space: { template: '<span><slot /></span>' },
  Tooltip: { props: ['title'], template: '<span :title="title"><slot /></span>' },
  Divider: { template: '<hr />' },
  Input: {
    props: ['value', 'placeholder'],
    emits: ['update:value'],
    template: '<input :value="value" :placeholder="placeholder" @input="$emit(\'update:value\', $event.target.value)" />',
  },
  Modal: { confirm: modalConfirm },
  message: {
    success: vi.fn(),
    warning: vi.fn(),
    error: vi.fn(),
  },
}))

describe('BaselineTable & BaselineVersionDrawer functional fixes', () => {
  let pinia: ReturnType<typeof createPinia>

  beforeEach(() => {
    pinia = createPinia()
    setActivePinia(pinia)
    modalConfirm.mockReset()
    vi.mocked(getBaselines).mockReset().mockResolvedValue({ baselines: [] })
    vi.mocked(getBaselineVersions).mockReset().mockResolvedValue({ versions: [] })
    vi.mocked(verifyBaseline).mockReset().mockResolvedValue({})
    vi.mocked(previewOptimize).mockReset().mockResolvedValue({ total: 50, keep: 30, move: 20 })
    vi.mocked(optimizeBaseline).mockReset().mockResolvedValue({ selected: 30, moved: 20 })
    vi.mocked(message.success).mockReset()
    vi.mocked(message.warning).mockReset()
    vi.mocked(message.error).mockReset()
  })

  it('passes clicked row version to optimize API and disables optimize on active/retired baselines', async () => {
    const store = useBaselineStore()
    store.baselines = [
      { camera_id: 'cam_01', version: 'v001', image_count: 50, session_label: 'day', status: 'ok', state: 'active' },
      { camera_id: 'cam_01', version: 'v002', image_count: 50, session_label: 'day', status: 'ok', state: 'retired' },
      { camera_id: 'cam_01', version: 'v003', image_count: 50, session_label: 'day', status: 'ok', state: 'draft' },
    ]
    modalConfirm.mockImplementation(({ onOk }) => onOk())

    const wrapper = mount(BaselineTable, { global: { plugins: [pinia] } })
    await flushPromises()

    const optBtn = (ver: string) => wrapper
      .get(`[data-version="${ver}"]`)
      .findAll('button')
      .find(b => b.text().includes('优化'))!

    expect(optBtn('v001').attributes('disabled')).toBeDefined()
    expect(optBtn('v002').attributes('disabled')).toBeDefined()
    expect(optBtn('v003').attributes('disabled')).toBeUndefined()

    await optBtn('v003').trigger('click')
    await flushPromises()

    expect(previewOptimize).toHaveBeenCalledWith({
      camera_id: 'cam_01',
      zone_id: 'default',
      version: 'v003',
      target_ratio: 0.2,
    })
    expect(optimizeBaseline).toHaveBeenCalledWith({
      camera_id: 'cam_01',
      zone_id: 'default',
      version: 'v003',
      target_ratio: 0.2,
    })
    wrapper.unmount()
  })

  it('uses verified_by_secondary for dual-person sign-off and blocks self-approval', async () => {
    const auth = useAuthStore()
    auth.currentUser = { username: 'eng_primary', role: 'engineer' }
    const store = useBaselineStore()
    store.versionDrawerVisible = true
    store.versionDrawerCamera = 'cam_01'
    store.baselineVersions = [
      {
        id: 1,
        camera_id: 'cam_01',
        zone_id: 'default',
        version: 'v004',
        state: 'draft',
        image_count: 40,
        verified_by: null,
        verified_at: null,
        verified_by_secondary: null,
        activated_at: null,
        retired_at: null,
        retirement_reason: null,
        group_id: null,
        created_at: null,
      },
      {
        id: 2,
        camera_id: 'cam_01',
        zone_id: 'default',
        version: 'v003',
        state: 'verified',
        image_count: 40,
        verified_by: 'eng_primary',
        verified_at: '2026-06-01T10:00:00Z',
        verified_by_secondary: 'eng_second',
        activated_at: null,
        retired_at: null,
        retirement_reason: null,
        group_id: null,
        created_at: null,
      },
    ]

    const wrapper = mount(BaselineVersionDrawer, { global: { plugins: [pinia] } })
    await flushPromises()

    // Dual-reviewer display in verified row
    expect(wrapper.get('[data-version="v003"]').text()).toContain('eng_primary / eng_second')

    // Click verify on draft row -> capture confirm modal config
    const verifyBtn = wrapper
      .get('[data-version="v004"]')
      .findAll('button')
      .find(b => b.text().trim() === '审核')!
    await verifyBtn.trigger('click')
    expect(Modal.confirm).toHaveBeenCalledTimes(1)
    const confirmOpts = modalConfirm.mock.calls[0]![0]

    // Mount the modal content to interact with verified_by_secondary input
    const contentWrapper = mount({ render: () => confirmOpts.content() })
    expect(contentWrapper.text()).toContain('eng_primary')
    const input = contentWrapper.get('input')
    expect(input.attributes('placeholder')).toContain('第二复核人')

    // Self-approval rejected before calling API
    await input.setValue('eng_primary')
    await expect(confirmOpts.onOk()).rejects.toThrow('dual_signoff_self_approval')
    expect(verifyBaseline).not.toHaveBeenCalled()
    expect(message.error).toHaveBeenCalledWith('双人复核人不能与当前主审批人相同')

    // Valid second reviewer submits verified_by_secondary without fake verified_by
    await input.setValue('eng_reviewer')
    await confirmOpts.onOk()
    await flushPromises()

    expect(verifyBaseline).toHaveBeenCalledWith({
      camera_id: 'cam_01',
      version: 'v004',
      verified_by_secondary: 'eng_reviewer',
    })
    contentWrapper.unmount()
    wrapper.unmount()
  })
})
