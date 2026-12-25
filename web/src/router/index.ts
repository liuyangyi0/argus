import { createRouter, createWebHistory } from 'vue-router'
import type { RouteLocationNormalized } from 'vue-router'
import BasicLayout from '../layouts/BasicLayout.vue'
import { useAuthStore } from '../stores/useAuthStore'

// Map legacy `?tab=` query values to new child routes
const MODELS_TAB_TO_PATH: Record<string, string> = {
  baselines: 'baseline',
  baseline: 'baseline',
  training: 'training',
  models: 'registry',
  registry: 'registry',
  comparison: 'comparison',
  labeling: 'labeling',
  threshold: 'threshold',
}

const SYSTEM_TAB_TO_PATH: Record<string, string> = {
  overview: 'overview',
  'model-status': 'model-status',
  config: 'config',
  audit: 'audit',
  degradation: 'degradation',
  modules: 'modules',
  classifier: 'classifier',
  segmenter: 'segmenter',
  imaging: 'imaging',
  'cross-camera': 'cross-camera',
  users: 'users',
  regions: 'regions',
}

function redirectFromTabQuery(prefix: string, mapping: Record<string, string>, defaultChild: string) {
  return (to: RouteLocationNormalized) => {
    const tab = typeof to.query.tab === 'string' ? to.query.tab : ''
    const child = mapping[tab] || defaultChild
    const { tab: _omit, ...rest } = to.query
    return { path: `${prefix}/${child}`, query: rest, hash: to.hash }
  }
}

function defaultModelsChild(): string {
  const auth = useAuthStore()
  return auth.hasRole(['admin', 'engineer']) ? 'baseline' : 'collections'
}

export function roleFallbackPath(path: string): string {
  if (path === '/models' || path.startsWith('/models/')) return '/models/collections'
  if (path === '/system' || path.startsWith('/system/')) return '/system/overview'
  return '/overview'
}

const router = createRouter({
  history: createWebHistory(),
  routes: [
    {
      path: '/',
      component: BasicLayout,
      redirect: '/overview',
      children: [
        {
          path: 'overview',
          name: 'overview',
          component: () => import('../views/Overview.vue'),
          meta: { title: '总览', requiresAuth: true },
        },
        {
          path: 'cameras',
          name: 'cameras',
          component: () => import('../views/Cameras.vue'),
          meta: { title: '摄像头', requiresAuth: true },
        },
        {
          path: 'cameras/:id',
          name: 'camera-detail',
          component: () => import('../views/CameraDetail.vue'),
          meta: { title: '摄像头详情', requiresAuth: true },
        },
        {
          path: 'analysis-tasks',
          name: 'analysis-tasks',
          component: () => import('../views/AnalysisTasks.vue'),
          meta: { title: '分析任务', requiresAuth: true },
        },
        {
          path: 'alerts',
          name: 'alerts',
          component: () => import('../views/Alerts.vue'),
          meta: { title: '告警', requiresAuth: true },
        },
        {
          path: 'reports',
          name: 'reports',
          component: () => import('../views/Reports.vue'),
          meta: { title: '报表', requiresAuth: true },
        },
        {
          path: 'models',
          component: () => import('../views/Models.vue'),
          meta: { title: '模型', requiresAuth: true },
          beforeEnter: (to) => {
            // Only redirect when targeting the parent itself (no child segment)
            // and a legacy ?tab= param needs to be honored, OR no child at all (default).
            if (to.matched.length && to.path.replace(/\/$/, '') === '/models') {
              return redirectFromTabQuery('/models', MODELS_TAB_TO_PATH, defaultModelsChild())(to)
            }
            return true
          },
          children: [
            {
              path: 'baseline',
              name: 'models-baseline',
              component: () => import('../views/models/BaselineView.vue'),
              meta: { title: '基线管理', requiresAuth: true, requiresRole: ['admin', 'engineer'] },
            },
            {
              path: 'training',
              name: 'models-training',
              component: () => import('../views/models/TrainingView.vue'),
              meta: { title: '训练与评估', requiresAuth: true, requiresRole: ['admin', 'engineer'] },
            },
            {
              path: 'registry',
              name: 'models-registry',
              component: () => import('../views/models/ModelsRegistryView.vue'),
              meta: { title: '模型与发布', requiresAuth: true, requiresRole: ['admin', 'engineer'] },
            },
            {
              path: 'comparison',
              name: 'models-comparison',
              component: () => import('../views/models/ComparisonView.vue'),
              meta: { title: 'A/B 对比', requiresAuth: true },
            },
            {
              path: 'labeling',
              name: 'models-labeling',
              component: () => import('../views/models/LabelingView.vue'),
              meta: { title: '标注队列', requiresAuth: true, requiresRole: ['admin', 'engineer', 'operator'] },
            },
            {
              path: 'threshold',
              name: 'models-threshold',
              component: () => import('../views/models/ThresholdView.vue'),
              meta: { title: '阈值预览', requiresAuth: true },
            },
            {
              path: 'collections',
              name: 'models-collections',
              component: () => import('../views/CollectionsView.vue'),
              meta: { title: '采集集合', requiresAuth: true },
            },
          ],
        },
        {
          path: 'training',
          redirect: '/models/training',
        },
        {
          path: 'system',
          component: () => import('../views/System.vue'),
          meta: { title: '系统', requiresAuth: true },
          beforeEnter: (to) => {
            if (to.matched.length && to.path.replace(/\/$/, '') === '/system') {
              return redirectFromTabQuery('/system', SYSTEM_TAB_TO_PATH, 'overview')(to)
            }
            return true
          },
          children: [
            {
              path: 'overview',
              name: 'system-overview',
              component: () => import('../views/system/OverviewView.vue'),
              meta: { title: '系统概览', requiresAuth: true },
            },
            {
              path: 'model-status',
              name: 'system-model-status',
              component: () => import('../views/system/ModelStatusView.vue'),
              meta: { title: '模型状态', requiresAuth: true },
            },
            {
              path: 'config',
              name: 'system-config',
              component: () => import('../views/system/ConfigView.vue'),
              meta: { title: '配置管理', requiresAuth: true, requiresRole: ['admin', 'engineer'] },
            },
            {
              path: 'audit',
              name: 'system-audit',
              component: () => import('../views/system/AuditView.vue'),
              meta: { title: '审计日志', requiresAuth: true, requiresRole: ['admin'] },
            },
            {
              path: 'degradation',
              name: 'system-degradation',
              component: () => import('../views/system/DegradationView.vue'),
              meta: { title: '降级事件', requiresAuth: true },
            },
            {
              path: 'modules',
              name: 'system-modules',
              component: () => import('../views/system/ModulesView.vue'),
              meta: { title: '功能模块', requiresAuth: true },
            },
            {
              path: 'classifier',
              name: 'system-classifier',
              component: () => import('../views/system/ClassifierView.vue'),
              meta: { title: '分类器', requiresAuth: true },
            },
            {
              path: 'segmenter',
              name: 'system-segmenter',
              component: () => import('../views/system/SegmenterView.vue'),
              meta: { title: '分割器', requiresAuth: true },
            },
            {
              path: 'imaging',
              name: 'system-imaging',
              component: () => import('../views/system/ImagingView.vue'),
              meta: { title: '多模态成像', requiresAuth: true },
            },
            {
              path: 'cross-camera',
              name: 'system-cross-camera',
              component: () => import('../views/system/CrossCameraView.vue'),
              meta: { title: '跨相机', requiresAuth: true },
            },
            {
              path: 'users',
              name: 'system-users',
              component: () => import('../views/system/UsersView.vue'),
              meta: { title: '用户管理', requiresAuth: true, requiresRole: ['admin'] },
            },
            {
              path: 'regions',
              name: 'system-regions',
              component: () => import('../views/system/RegionsView.vue'),
              meta: { title: '区域管理', requiresAuth: true, requiresRole: ['admin'] },
            },
          ],
        },
        {
          path: 'replay/:alertId',
          name: 'replay',
          component: () => import('../views/ReplayView.vue'),
          meta: { title: '录像回放', requiresAuth: true, requiresRole: ['admin', 'engineer', 'operator'] },
        },
        {
          path: 'replay/:alertId/storyboard',
          name: 'replay-storyboard',
          component: () => import('../views/StoryboardReplay.vue'),
          meta: { title: '多机位回放', requiresAuth: true, requiresRole: ['admin', 'engineer', 'operator'] },
        },
        {
          path: 'warehouse3D',
          name: 'warehouse3D',
          component: () => import('../views/Warehouse3D.vue'),
          meta: { title: '3D 演示', requiresAuth: true, demo: true },
        },
      ]
    }
  ],
})

router.beforeEach(async (to) => {
  document.title = `${to.meta.title || 'Argus'} - Argus`

  // Public routes: no identity check needed. Avoid hitting /api/me for
  // anonymous browsing of public pages.
  if (!to.meta.requiresAuth && !to.meta.requiresRole) return true

  const auth = useAuthStore()
  // Cache (60s) and in-flight de-dup are handled inside the store, so
  // rapid back-to-back navigations don't fan out to N concurrent requests.
  // Always enter the store so its 60-second TTL can expire. Reading
  // currentUser directly here would keep the first role forever and bypass
  // server-side disable/downgrade checks on subsequent navigations.
  const user = await auth.fetchCurrentUser()

  // Not authenticated: on 401 client.ts already triggered full-page redirect
  // to /login. On transient non-401 /api/me failures (5xx / network error),
  // redirect cleanly to /login with an error reason instead of stranding the
  // user on a blank page.
  if (!user) {
    if (auth.lastErrorStatus !== 401 && typeof window !== 'undefined' && window.location.pathname !== '/login') {
      const { message } = await import('ant-design-vue')
      message.error(auth.authError || '身份验证失败，请重新登录')
      const next = encodeURIComponent(to.fullPath || '/overview')
      window.location.href = `/login?next=${next}&reason=auth_error`
    }
    return false
  }

  // Role check (only for routes that opt in via meta.requiresRole).
  if (to.meta.requiresRole && Array.isArray(to.meta.requiresRole)) {
    if (!auth.hasRole(to.meta.requiresRole as string[])) {
      // Dynamic import to avoid module-init order issues with client.ts
      // (which also imports `message` from ant-design-vue).
      const { message } = await import('ant-design-vue')
      message.error('权限不足:你的角色无法访问此页面')
      // Cancelling an initial hard navigation leaves the forbidden URL in the
      // address bar. Redirect to a role-accessible page so direct links and
      // refreshes are denied consistently as well as in-app navigation.
      return { path: roleFallbackPath(to.path), replace: true }
    }
  }

  return true
})

export default router
