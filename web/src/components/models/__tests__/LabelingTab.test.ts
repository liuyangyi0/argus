import { mount, flushPromises } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import LabelingTab from '../LabelingTab.vue'
import { useAuthStore } from '../../../stores/useAuthStore'
import {
  getLabelingQueue,
  getLabelingStats,
  triggerRetrain,
} from '../../../api/labeling'
import { getTrainingHistory } from '../../../api/training'

vi.mock('../../../api/labeling', () => ({
  getLabelingQueue: vi.fn(),
  getLabelingStats: vi.fn(),
  labelEntry: vi.fn(),
  skipEntry: vi.fn(),
  triggerRetrain: vi.fn(),
  getLabelingImage: vi.fn(() => '/img.jpg'),
}))

vi.mock('../../../api/training', () => ({
  getTrainingHistory: vi.fn(),
}))

vi.mock('ant-design-vue', () => {
  const passThrough = { template: '<div><slot /><slot name="message" /><slot name="description" /></div>' }
  return {
    Card: passThrough,
    Table: { props: ['dataSource', 'columns'], template: '<div data-test="queue-table" />' },
    Button: {
      props: ['type', 'disabled', 'loading'],
      emits: ['click'],
      template: '<button type="button" :disabled="disabled" @click="$emit(\'click\', $event)"><slot name="icon" /><slot /></button>',
    },
    Space: passThrough,
    Select: Object.assign(
      { props: ['value'], template: '<select><slot /></select>' },
      { Option: { props: ['value'], template: '<option :value="value"><slot /></option>' } },
    ),
    Tag: passThrough,
    Image: { template: '<img />' },
    Statistic: { props: ['title', 'value'], template: '<span>{{ title }} {{ value }}</span>' },
    Row: passThrough,
    Col: passThrough,
    Modal: { props: ['open'], template: '<div v-if="open"><slot /></div>' },
    Empty: { template: '<div />' },
    Badge: { template: '<span />' },
    Progress: { template: '<span />' },
    Tooltip: { props: ['title'], template: '<span><slot /></span>' },
    Alert: passThrough,
    Typography: { Text: { template: '<span><slot /></span>' } },
    message: { success: vi.fn(), error: vi.fn() },
  }
})

vi.mock('@ant-design/icons-vue', () => ({
  CheckOutlined: { template: '<span />' },
  CloseOutlined: { template: '<span />' },
  ForwardOutlined: { template: '<span />' },
  ReloadOutlined: { template: '<span />' },
  ExperimentOutlined: { template: '<span />' },
  LineChartOutlined: { template: '<span />' },
}))

describe('LabelingTab RBAC', () => {
  beforeEach(() => {
    vi.mocked(getLabelingQueue).mockReset().mockResolvedValue({ entries: [] })
    vi.mocked(getLabelingStats).mockReset().mockResolvedValue({
      total: 10, pending: 4, labeled: 6, skipped: 0, by_label: { normal: 3, anomaly: 3 },
    })
    vi.mocked(getTrainingHistory).mockReset().mockResolvedValue({ records: [] })
    vi.mocked(triggerRetrain).mockReset().mockResolvedValue({ job_id: 'job_123' })
  })

  it('hides incremental retrain trigger from operators', async () => {
    const pinia = createPinia()
    setActivePinia(pinia)
    useAuthStore().currentUser = { username: 'op1', role: 'operator' }

    const wrapper = mount(LabelingTab, {
      props: { cameras: [{ camera_id: 'cam_01', name: 'Cam 1' }] },
      global: { plugins: [pinia] },
    })
    await flushPromises()

    expect(wrapper.text()).not.toContain('触发增量训练')
    expect(triggerRetrain).not.toHaveBeenCalled()
    wrapper.unmount()
  })

  it('allows engineers to trigger incremental retraining', async () => {
    const pinia = createPinia()
    setActivePinia(pinia)
    useAuthStore().currentUser = { username: 'eng1', role: 'engineer' }

    const wrapper = mount(LabelingTab, {
      props: { cameras: [{ camera_id: 'cam_01', name: 'Cam 1' }] },
      global: { plugins: [pinia] },
    })
    await flushPromises()

    const btn = wrapper.findAll('button').find(b => b.text().includes('触发增量训练'))
    expect(btn).toBeTruthy()
    await btn!.trigger('click')
    await flushPromises()

    expect(triggerRetrain).toHaveBeenCalledWith({
      camera_id: undefined,
      triggered_by: 'eng1',
    })
    wrapper.unmount()
  })

  it('gates incremental retrain button on untrained_labeled count rather than cumulative labeled count', async () => {
    vi.mocked(getLabelingStats).mockResolvedValueOnce({
      total: 12, pending: 2, labeled: 10, untrained_labeled: 2, skipped: 0, by_label: { normal: 5, anomaly: 5 },
    })
    const pinia = createPinia()
    setActivePinia(pinia)
    useAuthStore().currentUser = { username: 'eng1', role: 'engineer' }

    const wrapper = mount(LabelingTab, {
      props: { cameras: [{ camera_id: 'cam_01', name: 'Cam 1' }] },
      global: { plugins: [pinia] },
    })
    await flushPromises()

    const btn = wrapper.findAll('button').find(b => b.text().includes('触发增量训练'))!
    expect(btn.attributes('disabled')).toBeDefined()
    wrapper.unmount()
  })
})
