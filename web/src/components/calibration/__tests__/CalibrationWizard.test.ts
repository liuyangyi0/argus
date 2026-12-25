import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { describe, expect, it, vi } from 'vitest'

import CalibrationWizard from '../CalibrationWizard.vue'
import { useAuthStore } from '../../../stores/useAuthStore'

vi.mock('../../../api/client', () => ({
  api: { get: vi.fn(), post: vi.fn() },
  unwrap: vi.fn((r: unknown) => r),
}))

vi.mock('ant-design-vue', () => ({
  message: { success: vi.fn(), error: vi.fn() },
}))

const stubs = {
  'a-card': { props: ['title'], template: '<div><h3>{{ title }}</h3><slot /></div>' },
  'a-steps': { template: '<div><slot /></div>' },
  'a-step': { template: '<span />' },
  'a-button': {
    emits: ['click'],
    template: '<button type="button" @click="$emit(\'click\', $event)"><slot /></button>',
  },
  'a-space': { template: '<div><slot /></div>' },
  'a-upload': { template: '<div><slot /></div>' },
  'a-descriptions': { template: '<div><slot /></div>' },
  'a-descriptions-item': { template: '<div><slot /></div>' },
  'a-tag': { template: '<span><slot /></span>' },
}

describe('CalibrationWizard RBAC', () => {
  it.each(['viewer', 'operator'] as const)('hides upload/compute skip controls from %s role', (role) => {
    const pinia = createPinia()
    setActivePinia(pinia)
    useAuthStore().currentUser = { username: role, role }

    const wrapper = mount(CalibrationWizard, {
      props: { cameraId: 'cam_01' },
      global: { plugins: [pinia], stubs },
    })

    expect(wrapper.text()).toContain('检查标定状态')
    expect(wrapper.text()).not.toContain('跳过，直接上传')
    expect(wrapper.text()).not.toContain('选择 JSON 文件')
    expect(wrapper.text()).not.toContain('开始计算')
    wrapper.unmount()
  })

  it('shows upload and compute step for engineer role', async () => {
    const pinia = createPinia()
    setActivePinia(pinia)
    useAuthStore().currentUser = { username: 'eng', role: 'engineer' }

    const wrapper = mount(CalibrationWizard, {
      props: { cameraId: 'cam_01' },
      global: { plugins: [pinia], stubs },
    })

    const skipBtn = wrapper.findAll('button').find(b => b.text().includes('跳过，直接上传'))
    expect(skipBtn).toBeTruthy()
    await skipBtn!.trigger('click')

    expect(wrapper.text()).toContain('选择 JSON 文件')
    expect(wrapper.text()).toContain('开始计算')
    wrapper.unmount()
  })
})
