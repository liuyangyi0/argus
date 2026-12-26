import { mount } from '@vue/test-utils'
import { describe, expect, it } from 'vitest'

import HealthBadge from '../HealthBadge.vue'

describe('HealthBadge real CameraHealth field rendering', () => {
  it('never renders green 正常 when camera capture is stale', () => {
    const wrapper = mount(HealthBadge, {
      props: {
        connected: true,
        health: {
          connected: true,
          capture_state: 'stale',
          is_stale: true,
          detection_state: 'failed',
          detection_reason: 'capture_stale',
        },
      },
    })

    expect(wrapper.text()).toContain('画面停滞')
    expect(wrapper.text()).not.toContain('正常')
    expect(wrapper.get('.health-badge').attributes('title')).toContain('stale')
    wrapper.unmount()
  })

  it('shows 异常 when model_ready is false or consecutive_failures > 0', () => {
    const wrapper = mount(HealthBadge, {
      props: {
        connected: true,
        health: {
          connected: true,
          capture_state: 'receiving',
          model_ready: false,
          model_error: 'cuda_oom',
          consecutive_failures: 3,
          detection_state: 'failed',
        },
      },
    })

    expect(wrapper.text()).toContain('异常')
    expect(wrapper.text()).not.toContain('正常')
    expect(wrapper.get('.health-badge').attributes('title')).toContain('cuda_oom')
    expect(wrapper.get('.health-badge').attributes('title')).toContain('连续失败次数：3')
    wrapper.unmount()
  })

  it('shows 场景阻断 when scene_guard_usable is false', () => {
    const wrapper = mount(HealthBadge, {
      props: {
        connected: true,
        health: {
          connected: true,
          capture_state: 'receiving',
          scene_guard_usable: false,
          scene_guard_state: 'blocked',
          scene_guard_reason: 'pose_mismatch',
          detection_state: 'blocked',
        },
      },
    })

    expect(wrapper.text()).toContain('场景阻断')
    expect(wrapper.text()).not.toContain('正常')
    expect(wrapper.get('.health-badge').attributes('title')).toContain('pose_mismatch')
    wrapper.unmount()
  })

  it('shows 降级 when degraded is true and 正常 only when healthy', () => {
    const degraded = mount(HealthBadge, {
      props: {
        connected: true,
        health: { connected: true, capture_state: 'receiving', degraded: true },
      },
    })
    expect(degraded.text()).toContain('降级')
    expect(degraded.text()).not.toContain('正常')
    degraded.unmount()

    const healthy = mount(HealthBadge, {
      props: {
        connected: true,
        health: {
          connected: true,
          capture_state: 'receiving',
          detection_state: 'active',
          scene_guard_usable: true,
          scene_guard_state: 'matched',
          model_ready: true,
          consecutive_failures: 0,
        },
      },
    })
    expect(healthy.text()).toContain('正常')
    healthy.unmount()
  })
})
