import { defineComponent } from 'vue'
import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { useModelState, type UseModelStateOptions } from '../useModelState'
import { useAuthStore } from '../../stores/useAuthStore'
import { getTasks } from '../../api'
import { useWebSocket } from '../useWebSocket'

vi.mock('../../api', () => ({
  getCameras: vi.fn().mockResolvedValue({ cameras: [] }),
  getTasks: vi.fn().mockResolvedValue({ tasks: [] }),
  dismissTask: vi.fn().mockResolvedValue({}),
}))

vi.mock('../useWebSocket', () => ({
  useWebSocket: vi.fn(() => ({})),
}))

vi.mock('ant-design-vue', () => ({
  message: {
    error: vi.fn(),
  },
}))

function mountModelState(
  role: 'admin' | 'engineer' | 'operator' | 'viewer',
  options?: UseModelStateOptions,
) {
  const pinia = createPinia()
  setActivePinia(pinia)
  useAuthStore().currentUser = { username: role, role }

  let state!: ReturnType<typeof useModelState>
  const Harness = defineComponent({
    setup() {
      state = useModelState(options)
      return () => null
    },
  })
  const wrapper = mount(Harness, { global: { plugins: [pinia] } })
  return { wrapper, state }
}

describe('useModelState task polling RBAC', () => {
  beforeEach(() => {
    vi.mocked(getTasks).mockClear()
    vi.mocked(useWebSocket).mockClear()
  })

  it('does not subscribe to tasks WS or poll GET /api/tasks/json by default', async () => {
    const { wrapper } = mountModelState('viewer')
    expect(useWebSocket).not.toHaveBeenCalled()
    expect(getTasks).not.toHaveBeenCalled()
    wrapper.unmount()
  })

  it('skips tasks WS and GET /api/tasks/json for viewer/operator even when trackTasks is enabled', async () => {
    for (const role of ['viewer', 'operator'] as const) {
      const { wrapper, state } = mountModelState(role, { trackTasks: true })
      expect(useWebSocket).not.toHaveBeenCalled()
      await expect(state.loadTasks()).resolves.toBe(false)
      expect(getTasks).not.toHaveBeenCalled()
      wrapper.unmount()
    }
  })

  it('subscribes to tasks WS and loads tasks when trackTasks is enabled for engineer/admin', async () => {
    const { wrapper, state } = mountModelState('engineer', { trackTasks: true })
    expect(useWebSocket).toHaveBeenCalledTimes(1)
    expect(vi.mocked(useWebSocket).mock.calls[0]?.[0]).toMatchObject({
      topics: ['tasks'],
    })
    await expect(state.loadTasks()).resolves.toBe(true)
    expect(getTasks).toHaveBeenCalledTimes(1)
    wrapper.unmount()
  })
})
