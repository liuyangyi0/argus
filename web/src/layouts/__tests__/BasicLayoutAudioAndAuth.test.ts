import { mount } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { markRaw, nextTick } from 'vue'

import BasicLayout from '../BasicLayout.vue'
import { useAuthStore, type CurrentUser } from '../../stores/useAuthStore'
import { useWebSocket } from '../../composables/useWebSocket'
import { audioMuted, setAudioMuted } from '../../composables/useAudioAlert'

const routerPush = vi.hoisted(() => vi.fn())
const routeState = vi.hoisted(() => ({ path: '/overview' }))
const playAudioAlertSpy = vi.hoisted(() => vi.fn())

vi.mock('vue-router', () => ({
  useRoute: () => routeState,
  useRouter: () => ({ push: routerPush }),
}))

vi.mock('../../composables/useAudioAlert', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../../composables/useAudioAlert')>()
  return {
    ...actual,
    useAudioAlert: () => ({
      audioMuted: actual.audioMuted,
      setAudioMuted: actual.setAudioMuted,
      toggleAudioMute: actual.toggleAudioMute,
      playAudioAlert: playAudioAlertSpy,
    }),
  }
})

vi.mock('../../composables/useWebSocket', async () => {
  const { ref } = await import('vue')
  return {
    useWebSocket: vi.fn(() => ({
      connected: ref(true),
      reconnecting: ref(false),
      fallbackMode: ref(false),
      retryCount: ref(0),
      nextRetryIn: ref(0),
    })),
  }
})

vi.mock('../../composables/useSystemMode', () => ({
  useSystemMode: vi.fn(() => ({
    showBanner: { value: false },
    bannerLabel: { value: '' },
    bannerColor: { value: '#000' },
  })),
}))

vi.mock('../../components/DegradationBar.vue', () => ({
  default: { name: 'DegradationBar', template: '<div />' },
}))

vi.mock('../../components/ErrorBoundary.vue', () => ({
  default: { name: 'ErrorBoundary', template: '<div><slot /></div>' },
}))

vi.mock('../../components/system/ErrorCenterDrawer.vue', () => ({
  default: { name: 'ErrorCenterDrawer', template: '<div />' },
}))

vi.mock('@ant-design/icons-vue', () => ({
  AlertOutlined: { template: '<span />' },
  AppstoreOutlined: { template: '<span />' },
  BarChartOutlined: { template: '<span />' },
  BellOutlined: { template: '<span />' },
  DashboardOutlined: { template: '<span />' },
  DatabaseOutlined: { template: '<span />' },
  RightOutlined: { template: '<span />' },
  SettingOutlined: { template: '<span />' },
  VideoCameraOutlined: { template: '<span />' },
}))

vi.mock('ant-design-vue', () => ({
  Button: {
    emits: ['click'],
    template: '<button type="button" @click="$emit(\'click\', $event)"><slot /></button>',
  },
  Drawer: {
    props: ['open'],
    template: '<div v-if="open"><slot /></div>',
  },
  notification: { open: vi.fn() },
}))

const routerViewStub = {
  template: '<main><slot :Component="RouteComponent" /></main>',
  data() {
    return { RouteComponent: markRaw({ template: '<div />' }) }
  },
}

function mountLayout(user: CurrentUser) {
  const pinia = createPinia()
  setActivePinia(pinia)
  useAuthStore().currentUser = user
  return mount(BasicLayout, {
    global: {
      plugins: [pinia],
      stubs: {
        RouterLink: { props: ['to'], template: '<a :href="to"><slot /></a>' },
        RouterView: routerViewStub,
        KeepAlive: { template: '<div><slot /></div>' },
        'a-badge': { template: '<span><slot /></span>' },
        'a-button': {
          emits: ['click'],
          template: '<button type="button" @click="$emit(\'click\', $event)"><slot /></button>',
        },
        'a-dropdown': { template: '<span><slot /><slot name="overlay" /></span>' },
        'a-avatar': { template: '<span><slot /></span>' },
        'a-tag': { template: '<span><slot /></span>' },
        'a-menu': { template: '<span><slot /></span>' },
        'a-menu-item': { template: '<span><slot /></span>' },
        'a-menu-divider': { template: '<hr />' },
      },
    },
  })
}

describe('BasicLayout audio alerts & auth metadata UX', () => {
  beforeEach(() => {
    routerPush.mockReset()
    playAudioAlertSpy.mockReset()
    vi.mocked(useWebSocket).mockClear()
    setAudioMuted(false)
  })

  afterEach(() => {
    setAudioMuted(false)
  })

  it('subscribes to audio_alert WS topic, forwards payloads, and wires mute toggle button', async () => {
    const wrapper = mountLayout({ username: 'admin', role: 'admin', auth_enabled: true })
    const wsOptions = vi.mocked(useWebSocket).mock.calls[0]![0]
    expect(wsOptions.topics).toContain('audio_alert')

    wsOptions.onMessage?.('audio_alert', {
      severity: 'high',
      camera_id: 'cam_01',
      sound: 'beep_double_voice',
      voice_template: '{camera} 异常',
    })
    expect(playAudioAlertSpy).toHaveBeenCalledWith({
      severity: 'high',
      camera_id: 'cam_01',
      sound: 'beep_double_voice',
      voice_template: '{camera} 异常',
    })

    const muteBtn = wrapper.get('[data-test="audio-mute-toggle"]')
    expect(muteBtn.attributes('aria-pressed')).toBe('false')
    await muteBtn.trigger('click')
    expect(audioMuted.value).toBe(true)
    expect(muteBtn.attributes('aria-pressed')).toBe('true')
    wrapper.unmount()
  })

  it('shows non-blocking auth-disabled hint and dismissible bootstrap password banner', async () => {
    const wrapper = mountLayout({
      username: 'admin',
      role: 'admin',
      auth_enabled: false,
      auth_method: 'disabled',
      requires_password_change: true,
    })

    expect(wrapper.find('[data-test="auth-disabled-hint"]').exists()).toBe(true)
    expect(wrapper.get('[data-test="auth-disabled-hint"]').text()).toContain('无认证模式')
    expect(wrapper.get('[data-test="auth-disabled-hint"]').attributes('title')).toContain('auth.enabled=false')

    const banner = wrapper.get('[data-test="bootstrap-password-banner"]')
    expect(banner.text()).toContain('默认初始密码')

    const usersBtn = banner.findAll('button').find(b => b.text().includes('前往用户管理'))!
    await usersBtn.trigger('click')
    expect(routerPush).toHaveBeenCalledWith('/system/users')

    const dismissBtn = banner.findAll('button').find(b => b.text().includes('稍后提醒'))!
    await dismissBtn.trigger('click')
    await nextTick()
    expect(wrapper.find('[data-test="bootstrap-password-banner"]').exists()).toBe(false)
    wrapper.unmount()
  })
})
