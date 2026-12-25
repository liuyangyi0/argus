import { mount, flushPromises } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import AlertsTable from '../AlertsTable.vue'
import { getAlertGroup } from '../../../api'
import { useAlertStore } from '../../../stores/useAlertStore'
import type { AlertSummary } from '../../../types/api'

let pinia: ReturnType<typeof createPinia>

vi.mock('../../../api', () => ({
  getAlertGroup: vi.fn(),
  getAlerts: vi.fn(),
  getCameras: vi.fn(),
  acknowledgeAlert: vi.fn(),
  markFalsePositive: vi.fn(),
  deleteAlert: vi.fn(),
  bulkDeleteAlerts: vi.fn(),
  bulkAcknowledge: vi.fn(),
  bulkFalsePositive: vi.fn(),
}))

vi.mock('../../../api/alerts', () => ({
  confirmRealAnomaly: vi.fn(),
}))

vi.mock('ant-design-vue', () => ({
  Tag: { template: '<span><slot /></span>' },
  Button: { template: '<button type="button"><slot name="icon" /><slot /></button>' },
  Space: { template: '<span><slot /></span>' },
  Typography: { Text: { template: '<span><slot /></span>' } },
  Tooltip: { template: '<span><slot /></span>' },
  Popover: {
    props: ['open'],
    template: '<span><slot /><div v-if="open" data-test="group-popover"><slot name="content" /></div></span>',
  },
  List: {
    props: ['dataSource'],
    Item: { template: '<span><slot /></span>' },
    template: '<div><slot v-for="item in (dataSource || [])" :key="item.alert_id" name="renderItem" :item="item" /></div>',
  },
  Spin: { template: '<span />' },
  message: { error: vi.fn(), success: vi.fn() },
}))

vi.mock('@ant-design/icons-vue', () => ({
  CheckCircleOutlined: { template: '<span />' },
  StopOutlined: { template: '<span />' },
  DeleteOutlined: { template: '<span />' },
}))

vi.mock('../../common/ResponsiveTable.vue', () => ({
  default: {
    props: ['dataSource', 'customRow'],
    template: `
      <div>
        <div
          v-for="record in dataSource"
          :key="record.alert_id"
          data-test="alert-row"
          v-bind="customRow(record)"
        >
          <slot name="bodyCell" :column="{ key: 'severity' }" :record="record" />
          <button type="button" class="nested-control">nested action</button>
        </div>
      </div>
    `,
  },
}))

vi.mock('../../common/DangerousActionConfirm.vue', () => ({
  default: { template: '<button type="button"><slot /></button>' },
}))

describe('AlertsTable keyboard interaction', () => {
  beforeEach(() => {
    pinia = createPinia()
    setActivePinia(pinia)
  })

  it('opens a focused row with Enter or Space without hijacking nested controls', async () => {
    const record = {
      alert_id: 'alert-keyboard-1',
      timestamp: '2026-05-25T00:00:00Z',
      camera_id: 'cam_01',
      zone_id: 'DEFAULT',
      severity: 'medium' as const,
      workflow_status: 'new',
      anomaly_score: 0.8,
      acknowledged: false,
      false_positive: false,
      has_recording: false,
      recording_status: null,
      notes: '',
    }
    const store = useAlertStore()
    store.alerts = [record]
    store.totalAlerts = 1

    const wrapper = mount(AlertsTable, {
      global: { plugins: [pinia] },
    })
    const row = wrapper.get('[data-test="alert-row"]')

    expect(row.attributes('role')).toBe('button')
    expect(row.attributes('tabindex')).toBe('0')
    expect(row.attributes('aria-label')).toContain('alert-keyboard-1')

    await row.trigger('keydown', { key: 'Enter' })
    await row.trigger('keydown', { key: ' ' })

    expect(wrapper.emitted('select')).toEqual([[record], [record]])

    await wrapper.get('.nested-control').trigger('keydown', { key: 'Enter' })
    expect(wrapper.emitted('select')).toHaveLength(2)
  })

  it('discards stale event-group popover responses after switching groups quickly', async () => {
    let resolveGroupA!: (v: { alerts: AlertSummary[] }) => void
    vi.mocked(getAlertGroup)
      .mockReset()
      .mockImplementationOnce(() => new Promise(resolve => { resolveGroupA = resolve }))
      .mockResolvedValueOnce({
        alerts: [{
          alert_id: 'b-1', timestamp: '2026-05-25T00:00:00Z', camera_id: 'cam_01', zone_id: 'Z1',
          severity: 'high', workflow_status: 'new', anomaly_score: 0.991, acknowledged: false,
          false_positive: false, has_recording: false, recording_status: null, notes: '',
        }],
      })

    const store = useAlertStore()
    store.alerts = [
      {
        alert_id: 'row-a', timestamp: '2026-05-25T00:00:00Z', camera_id: 'cam_01', zone_id: 'Z1',
        severity: 'medium', workflow_status: 'new', anomaly_score: 0.6, acknowledged: false,
        false_positive: false, has_recording: false, recording_status: null, notes: '',
        event_group_id: 'grp-a', event_group_count: 2,
      },
      {
        alert_id: 'row-b', timestamp: '2026-05-25T00:00:00Z', camera_id: 'cam_01', zone_id: 'Z1',
        severity: 'high', workflow_status: 'new', anomaly_score: 0.9, acknowledged: false,
        false_positive: false, has_recording: false, recording_status: null, notes: '',
        event_group_id: 'grp-b', event_group_count: 3,
      },
    ]
    store.totalAlerts = 2

    const wrapper = mount(AlertsTable, { global: { plugins: [pinia] } })
    const groupButtons = wrapper.findAll('[role="button"][aria-label*="同组"]')
    expect(groupButtons).toHaveLength(2)

    await groupButtons[0]!.trigger('click')
    await groupButtons[1]!.trigger('click')
    await flushPromises()

    expect(wrapper.get('[data-test="group-popover"]').text()).toContain('0.991')

    resolveGroupA({
      alerts: [{
        alert_id: 'a-1', timestamp: '2026-05-25T00:00:00Z', camera_id: 'cam_01', zone_id: 'Z1',
        severity: 'low', workflow_status: 'new', anomaly_score: 0.123, acknowledged: false,
        false_positive: false, has_recording: false, recording_status: null, notes: '',
      }],
    })
    await flushPromises()

    expect(wrapper.get('[data-test="group-popover"]').text()).toContain('0.991')
    expect(wrapper.get('[data-test="group-popover"]').text()).not.toContain('0.123')
    wrapper.unmount()
  })
})
