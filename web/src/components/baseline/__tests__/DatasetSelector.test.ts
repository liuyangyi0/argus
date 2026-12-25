import { flushPromises, mount } from '@vue/test-utils'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import DatasetSelector from '../DatasetSelector.vue'
import { getBaselineCollections } from '../../../api/baselines'
import type { DatasetSelection } from '../../../types/api'

vi.mock('../../../api/baselines', () => ({
  getBaselineCollections: vi.fn(),
}))

vi.mock('ant-design-vue', () => ({
  message: { error: vi.fn() },
}))

const stubs = {
  'a-spin': { template: '<div><slot /></div>' },
  'a-checkbox': {
    props: ['checked'],
    template: '<input type="checkbox" :checked="checked" />',
  },
  'a-tag': { template: '<span><slot /></span>' },
}

describe('DatasetSelector preselection hydration', () => {
  beforeEach(() => {
    vi.mocked(getBaselineCollections).mockReset()
  })

  it('hydrates selectedKeys from modelValue when collections finish loading instead of wiping to null', async () => {
    vi.mocked(getBaselineCollections).mockResolvedValue({
      collections: [
        {
          camera_id: 'cam_01',
          zone_id: 'default',
          version: 'v1',
          image_count: 120,
          status: 'ok',
          session_label: '白班基线',
        },
        {
          camera_id: 'cam_01',
          zone_id: 'default',
          version: 'v2',
          image_count: 80,
          status: 'ok',
          session_label: '夜班基线',
        },
      ],
    })

    const initialSelection: DatasetSelection = {
      items: [{ camera_id: 'cam_01', zone_id: 'default', version: 'v1', session_label: '白班基线' }],
      total_frames: 120,
    }

    const wrapper = mount(DatasetSelector, {
      props: {
        cameraId: 'cam_01',
        modelValue: initialSelection,
      },
      global: { stubs },
    })

    await flushPromises()

    expect(wrapper.text()).toContain('已选 1 项 · 合并 120 帧')
    const rows = wrapper.findAll('.row')
    expect(rows[0]!.classes()).toContain('selected')
    expect(rows[1]!.classes()).not.toContain('selected')
    const emitted = wrapper.emitted('update:modelValue') ?? []
    expect(emitted.some(([val]) => val === null)).toBe(false)
    wrapper.unmount()
  })
})
