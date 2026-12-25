import { mount, flushPromises } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import ModelComparison from '../ModelComparison.vue'
import { useAuthStore } from '../../../stores/useAuthStore'
import {
  getABDistribution,
  getABScores,
  getModelRegistry,
  getShadowReport,
  runABLiveCompare,
} from '../../../api'

vi.mock('vue-router', () => ({
  useRoute: () => ({ query: { camera: 'cam_01' } }),
}))

vi.mock('vue-echarts', () => ({
  default: { template: '<div data-test="chart" />' },
}))

vi.mock('../../../api', () => ({
  getModelRegistry: vi.fn(),
  getShadowReport: vi.fn(),
  getABScores: vi.fn(),
  getABDistribution: vi.fn(),
  runABLiveCompare: vi.fn(),
}))

vi.mock('ant-design-vue', () => {
  const passThrough = { template: '<div><slot /></div>' }
  return {
    Card: passThrough,
    Select: Object.assign(
      { props: ['value'], emits: ['update:value'], template: '<select :value="value"><slot /></select>' },
      { Option: { props: ['value'], template: '<option :value="value"><slot /></option>' } },
    ),
    Button: {
      props: ['type', 'disabled', 'loading', 'ghost'],
      emits: ['click'],
      template: '<button type="button" :disabled="disabled" @click="$emit(\'click\', $event)"><slot name="icon" /><slot /></button>',
    },
    Space: passThrough,
    Statistic: { props: ['title', 'value'], template: '<span>{{ title }} {{ value }}</span>' },
    Tag: passThrough,
    Slider: { props: ['value'], template: '<input type="range" :value="value" />' },
    Spin: passThrough,
    Row: passThrough,
    Col: passThrough,
    Empty: { template: '<div />' },
    Segmented: { props: ['value', 'options'], template: '<div />' },
    message: { warning: vi.fn(), error: vi.fn(), success: vi.fn() },
  }
})

vi.mock('@ant-design/icons-vue', () => ({
  CameraOutlined: { template: '<span />' },
  ThunderboltOutlined: { template: '<span />' },
  ReloadOutlined: { template: '<span />' },
}))

describe('ModelComparison RBAC', () => {
  beforeEach(() => {
    vi.mocked(getModelRegistry).mockReset().mockResolvedValue({
      models: [{ model_version_id: 'v_shadow', stage: 'shadow', camera_id: 'cam_01', model_type: 'patchcore' }],
      total: 1,
    } as never)
    vi.mocked(getShadowReport).mockReset().mockResolvedValue({
      total_samples: 10,
      production_alert_rate: 0.1,
      shadow_alert_rate: 0.1,
      false_positive_delta: 0,
      avg_score_divergence: 0.02,
      avg_shadow_latency_ms: 12,
    })
    vi.mocked(getABScores).mockReset().mockResolvedValue({ scores: [], total: 0, shadow_version_id: 'v_shadow' })
    vi.mocked(getABDistribution).mockReset().mockResolvedValue({
      bin_edges: [], production_counts: [], shadow_counts: [], total_samples: 0,
    })
    vi.mocked(runABLiveCompare).mockReset().mockResolvedValue({ production_score: 0.2, shadow_score: 0.3 })
  })

  it.each(['viewer', 'operator'] as const)('hides live A/B compare from %s role', async (role) => {
    const pinia = createPinia()
    setActivePinia(pinia)
    useAuthStore().currentUser = { username: role, role }

    const wrapper = mount(ModelComparison, {
      props: { cameras: [{ camera_id: 'cam_01', name: 'Cam 1' }] },
      global: { plugins: [pinia] },
    })
    await flushPromises()

    expect(wrapper.text()).not.toContain('抓帧对比')
    expect(runABLiveCompare).not.toHaveBeenCalled()
    wrapper.unmount()
  })

  it('allows engineers to run live A/B compare', async () => {
    const pinia = createPinia()
    setActivePinia(pinia)
    useAuthStore().currentUser = { username: 'eng1', role: 'engineer' }

    const wrapper = mount(ModelComparison, {
      props: { cameras: [{ camera_id: 'cam_01', name: 'Cam 1' }] },
      global: { plugins: [pinia] },
    })
    await flushPromises()

    const liveBtn = wrapper.findAll('button').find(b => b.text().includes('抓帧对比'))
    expect(liveBtn).toBeTruthy()
    await liveBtn!.trigger('click')
    await flushPromises()

    expect(runABLiveCompare).toHaveBeenCalledWith('cam_01', 'v_shadow')
    wrapper.unmount()
  })
})
