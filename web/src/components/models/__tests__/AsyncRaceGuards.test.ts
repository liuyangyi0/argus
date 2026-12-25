import { mount, flushPromises } from '@vue/test-utils'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import MetricsChart from '../MetricsChart.vue'
import BaselineImagesPanel from '../BaselineImagesPanel.vue'
import { getTrainingMetrics } from '../../../api/training'
import { listBaselineImages, type BaselineImageListResponse } from '../../../api/baselines'
import type { TrainingMetricsResponse } from '../../../types/api'

vi.mock('vue-echarts', () => ({
  default: { template: '<div data-test="chart" />' },
}))

vi.mock('../../../api/training', () => ({
  getTrainingMetrics: vi.fn(),
}))

vi.mock('../../../api/baselines', () => ({
  listBaselineImages: vi.fn(),
  deleteBaselineImage: vi.fn(),
  uploadBaselineImage: vi.fn(),
  baselineImageContentUrl: vi.fn((c: string, v: string, f: string) => `/img/${c}/${v}/${f}`),
}))

vi.mock('ant-design-vue', () => {
  const passThrough = { template: '<div><slot /></div>' }
  return {
    Card: passThrough,
    Slider: { props: ['value'], template: '<input type="range" :value="value" />' },
    Statistic: { props: ['title', 'value'], template: '<span>{{ title }} {{ value }}</span>' },
    Row: passThrough,
    Col: passThrough,
    Spin: passThrough,
    Typography: { Text: passThrough, Title: passThrough },
    Alert: { props: ['message'], template: '<div>{{ message }}</div>' },
    Button: { emits: ['click'], template: '<button type="button" @click="$emit(\'click\')"><slot /></button>' },
    Empty: Object.assign({ template: '<div><slot name="description" /><slot /></div>' }, { PRESENTED_IMAGE_SIMPLE: 'simple' }),
    Popconfirm: passThrough,
    Segmented: { props: ['value'], template: '<div />' },
    Space: passThrough,
    Tooltip: { template: '<div><slot name="title" /><slot /></div>' },
    Upload: Object.assign(passThrough, { Dragger: passThrough }),
    message: { success: vi.fn(), warning: vi.fn(), error: vi.fn() },
  }
})

vi.mock('@ant-design/icons-vue', () => ({
  ReloadOutlined: { template: '<span />' },
  ThunderboltOutlined: { template: '<span />' },
  InfoCircleOutlined: { template: '<span />' },
  InboxOutlined: { template: '<span />' },
  DeleteOutlined: { template: '<span />' },
}))

describe('stale async request-sequence guards', () => {
  beforeEach(() => {
    vi.mocked(getTrainingMetrics).mockReset()
    vi.mocked(listBaselineImages).mockReset()
  })

  it('MetricsChart ignores stale metrics response after recordId switches', async () => {
    let resolveOld!: (v: TrainingMetricsResponse) => void
    vi.mocked(getTrainingMetrics)
      .mockImplementationOnce(() => new Promise(resolve => { resolveOld = resolve }))
      .mockResolvedValueOnce({
        record_id: 2,
        has_labeled_eval: false,
        message: 'Record 2 newest message',
      })

    const wrapper = mount(MetricsChart, { props: { recordId: 1 } })
    await wrapper.setProps({ recordId: 2 })
    await flushPromises()
    expect(wrapper.text()).toContain('Record 2 newest message')

    resolveOld({
      record_id: 1,
      has_labeled_eval: false,
      message: 'Record 1 STALE message',
    })
    await flushPromises()
    expect(wrapper.text()).toContain('Record 2 newest message')
    expect(wrapper.text()).not.toContain('Record 1 STALE message')
    wrapper.unmount()
  })

  it('BaselineImagesPanel ignores stale image list response after version switches', async () => {
    let resolveOld!: (v: BaselineImageListResponse) => void
    vi.mocked(listBaselineImages)
      .mockImplementationOnce(() => new Promise(resolve => { resolveOld = resolve }))
      .mockResolvedValueOnce({
        camera_id: 'cam_01',
        version: 'v2',
        zone_id: 'default',
        state: 'draft',
        is_active: false,
        total: 1,
        total_bytes: 1024,
        images: [{ filename: 'newest_v2.jpg', size_bytes: 1024, created_at: '2026-05-25T00:00:00Z' }],
      })

    const wrapper = mount(BaselineImagesPanel, {
      props: { cameraId: 'cam_01', version: 'v1' },
    })
    await wrapper.setProps({ version: 'v2' })
    await flushPromises()
    expect(wrapper.text()).toContain('newest_v2.jpg')

    resolveOld({
      camera_id: 'cam_01',
      version: 'v1',
      zone_id: 'default',
      state: 'draft',
      is_active: false,
      total: 1,
      total_bytes: 512,
      images: [{ filename: 'stale_v1.jpg', size_bytes: 512, created_at: '2026-05-24T00:00:00Z' }],
    })
    await flushPromises()
    expect(wrapper.text()).toContain('newest_v2.jpg')
    expect(wrapper.text()).not.toContain('stale_v1.jpg')
    wrapper.unmount()
  })
})
