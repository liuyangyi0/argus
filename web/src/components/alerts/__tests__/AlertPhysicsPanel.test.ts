import { mount, flushPromises } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import AlertPhysicsPanel from '../AlertPhysicsPanel.vue'
import { useAuthStore } from '../../../stores/useAuthStore'
import { getAlertTrajectory, type TrajectoryResponse } from '../../../api/physics'

vi.mock('../../../api/physics', () => ({
  getAlertTrajectory: vi.fn(),
}))

const stubs = {
  'a-card': { props: ['title'], template: '<section data-test="physics-card"><h3>{{ title }}</h3><slot /></section>' },
  'a-descriptions': { template: '<div><slot /></div>' },
  'a-descriptions-item': { props: ['label'], template: '<div><span>{{ label }}</span><slot /></div>' },
  'a-tag': { template: '<span><slot /></span>' },
}

function trajectory(alertId: string, speed: number): TrajectoryResponse {
  return {
    alert_id: alertId,
    primary: {
      speed_ms: speed,
      speed_px_per_sec: 100,
      trajectory_model: 'free_fall',
      origin: { x_mm: 0, y_mm: 0, z_mm: 1000 },
      landing: { x_mm: 10, y_mm: 10, z_mm: 0 },
    },
    trajectories: [],
    classification: null,
  }
}

describe('AlertPhysicsPanel watcher and RBAC', () => {
  beforeEach(() => {
    vi.mocked(getAlertTrajectory).mockReset()
  })

  it('blocks trajectory fetches for viewer role', async () => {
    const pinia = createPinia()
    setActivePinia(pinia)
    useAuthStore().currentUser = { username: 'viewer', role: 'viewer' }

    const wrapper = mount(AlertPhysicsPanel, {
      props: { alertId: 'alert-1' },
      global: { plugins: [pinia], stubs },
    })
    await flushPromises()

    expect(getAlertTrajectory).not.toHaveBeenCalled()
    expect(wrapper.find('[data-test="physics-card"]').exists()).toBe(false)
    wrapper.unmount()
  })

  it('reloads when alertId changes and discards stale out-of-order responses', async () => {
    const pinia = createPinia()
    setActivePinia(pinia)
    useAuthStore().currentUser = { username: 'op', role: 'operator' }

    let resolveFirst!: (value: TrajectoryResponse) => void
    vi.mocked(getAlertTrajectory)
      .mockImplementationOnce(() => new Promise(resolve => { resolveFirst = resolve }))
      .mockResolvedValueOnce(trajectory('alert-2', 9.5))

    const wrapper = mount(AlertPhysicsPanel, {
      props: { alertId: 'alert-1' },
      global: { plugins: [pinia], stubs },
    })
    await wrapper.setProps({ alertId: 'alert-2' })
    await flushPromises()

    expect(wrapper.text()).toContain('9.50 m/s')

    // Late resolution for alert-1 must not overwrite alert-2
    resolveFirst(trajectory('alert-1', 1.25))
    await flushPromises()
    expect(wrapper.text()).toContain('9.50 m/s')
    expect(wrapper.text()).not.toContain('1.25 m/s')
    wrapper.unmount()
  })
})
