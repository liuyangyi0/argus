import { nextTick } from 'vue'
import { mount } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const state = vi.hoisted(() => ({
  routerPush: vi.fn(),
  controlsDispose: vi.fn(),
  rendererDispose: vi.fn(),
  gridDisposes: [] as ReturnType<typeof vi.fn>[],
  arrowDisposes: [] as ReturnType<typeof vi.fn>[],
  rendererDom: null as HTMLCanvasElement | null,
}))

vi.mock('vue-router', () => ({
  useRouter: () => ({ push: state.routerPush }),
}))

vi.mock('three/examples/jsm/controls/OrbitControls.js', () => ({
  OrbitControls: class {
    target = { set: vi.fn() }
    enableDamping = false
    dampingFactor = 0
    maxPolarAngle = 0
    minDistance = 0
    maxDistance = 0
    update = vi.fn()
    dispose = state.controlsDispose
  },
}))

vi.mock('three', () => {
  class Vec3 {
    x = 0; y = 0; z = 0
    constructor(x = 0, y = 0, z = 0) { this.x = x; this.y = y; this.z = z }
    set(x: number, y: number, z: number) { this.x = x; this.y = y; this.z = z; return this }
    copy(v: Vec3) { this.x = v.x; this.y = v.y; this.z = v.z; return this }
    normalize() { return this }
  }
  class Obj3D {
    children: Obj3D[] = []
    position = new Vec3()
    rotation = new Vec3()
    scale = new Vec3(1, 1, 1)
    userData: Record<string, unknown> = {}
    visible = true
    castShadow = false
    receiveShadow = false
    geometry?: { dispose: ReturnType<typeof vi.fn>; translate?: ReturnType<typeof vi.fn>; rotateX?: ReturnType<typeof vi.fn>; rotateY?: ReturnType<typeof vi.fn>; setFromPoints?: () => unknown }
    material?: { dispose: ReturnType<typeof vi.fn>; transparent?: boolean; opacity?: number; map?: { dispose: ReturnType<typeof vi.fn> } }
    add(...items: Obj3D[]) { this.children.push(...items) }
    traverse(fn: (obj: Obj3D) => void) {
      fn(this)
      this.children.forEach(c => c.traverse(fn))
    }
  }
  class Geom {
    dispose = vi.fn()
    translate = vi.fn(() => this)
    rotateX = vi.fn(() => this)
    rotateY = vi.fn(() => this)
    setFromPoints = vi.fn(() => this)
    setAttribute = vi.fn(() => this)
    setIndex = vi.fn(() => this)
    computeVertexNormals = vi.fn(() => this)
  }
  class Mat {
    transparent = false
    opacity = 1
    map?: { dispose: ReturnType<typeof vi.fn> }
    dispose = vi.fn()
    constructor(opts?: { map?: { dispose: ReturnType<typeof vi.fn> } }) { this.map = opts?.map }
  }
  return {
    Color: class {},
    Fog: class {},
    FogExp2: class {},
    Scene: class extends Obj3D { background: unknown = null; fog: unknown = null },
    PerspectiveCamera: class extends Obj3D {
      aspect = 1
      lookAt = vi.fn()
      updateProjectionMatrix = vi.fn()
    },
    WebGLRenderer: class {
      domElement: HTMLCanvasElement
      shadowMap = { enabled: false, type: 0 }
      outputColorSpace = ''
      toneMapping = 0
      toneMappingExposure = 1
      constructor() {
        this.domElement = document.createElement('canvas')
        state.rendererDom = this.domElement
      }
      setSize = vi.fn()
      setPixelRatio = vi.fn()
      render = vi.fn()
      dispose = state.rendererDispose
    },
    Raycaster: class { setFromCamera = vi.fn(); intersectObjects = vi.fn(() => []) },
    Vector2: class { x = 0; y = 0 },
    Vector3: Vec3,
    Group: class extends Obj3D {},
    AmbientLight: class extends Obj3D {},
    DirectionalLight: class extends Obj3D { shadow = { mapSize: { width: 0, height: 0 }, camera: { near: 0, far: 0, left: 0, right: 0, top: 0, bottom: 0 } } },
    PointLight: class extends Obj3D {},
    GridHelper: class extends Obj3D {
      dispose = (() => { const fn = vi.fn(); state.gridDisposes.push(fn); return fn })()
      constructor() { super(); this.geometry = new Geom(); this.material = new Mat() }
    },
    ArrowHelper: class extends Obj3D {
      dispose = (() => { const fn = vi.fn(); state.arrowDisposes.push(fn); return fn })()
      constructor() { super(); this.geometry = new Geom(); this.material = new Mat() }
    },
    Mesh: class extends Obj3D {
      constructor(g?: Geom, m?: Mat) { super(); this.geometry = g; this.material = m }
    },
    Line: class extends Obj3D {
      constructor(g?: Geom, m?: Mat) { super(); this.geometry = g; this.material = m }
    },
    LineSegments: class extends Obj3D {
      constructor(g?: Geom, m?: Mat) { super(); this.geometry = g; this.material = m }
    },
    Sprite: class extends Obj3D {
      constructor(m?: Mat) { super(); this.material = m }
    },
    BoxGeometry: Geom,
    BufferGeometry: Geom,
    Float32BufferAttribute: class {},
    EdgesGeometry: Geom,
    PlaneGeometry: Geom,
    CylinderGeometry: Geom,
    TorusGeometry: Geom,
    ConeGeometry: Geom,
    SphereGeometry: Geom,
    Shape: class { moveTo = vi.fn(); lineTo = vi.fn(); absarc = vi.fn(); closePath = vi.fn() },
    ShapeGeometry: Geom,
    MeshStandardMaterial: Mat,
    MeshBasicMaterial: Mat,
    LineBasicMaterial: Mat,
    SpriteMaterial: Mat,
    CanvasTexture: class { colorSpace = ''; needsUpdate = false; dispose = vi.fn() },
    TextureLoader: class { load = vi.fn(() => ({ colorSpace: '', dispose: vi.fn() })) },
    MathUtils: { degToRad: (d: number) => (d * Math.PI) / 180 },
    DoubleSide: 2,
    PCFSoftShadowMap: 1,
    SRGBColorSpace: 'srgb',
    ACESFilmicToneMapping: 1,
  }
})

import Warehouse3D from '../Warehouse3D.vue'

const stubs = {
  'a-card': { template: '<div><slot /></div>' },
  'a-button': {
    emits: ['click'],
    template: '<button type="button" @click="$emit(\'click\', $event)"><slot /></button>',
  },
  'a-tag': { template: '<span><slot /></span>' },
  'a-descriptions': { template: '<div><slot /></div>' },
  'a-descriptions-item': { template: '<div><slot /></div>' },
  'a-empty': { template: '<div />' },
  'a-input-search': { template: '<input />' },
  'a-list': { template: '<div><slot /></div>' },
  'a-list-item': { template: '<div><slot /></div>' },
  'a-list-item-meta': { template: '<div><slot /></div>' },
}

describe('Warehouse3D cleanup and actions', () => {
  beforeEach(() => {
    state.routerPush.mockReset()
    state.controlsDispose.mockReset()
    state.rendererDispose.mockReset()
    state.gridDisposes.length = 0
    state.arrowDisposes.length = 0
    state.rendererDom = null
    vi.stubGlobal('requestAnimationFrame', vi.fn(() => 42))
    vi.stubGlobal('cancelAnimationFrame', vi.fn())
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      clearRect: vi.fn(),
      fillRect: vi.fn(),
      strokeRect: vi.fn(),
      fillText: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      arcTo: vi.fn(),
      quadraticCurveTo: vi.fn(),
      closePath: vi.fn(),
      fill: vi.fn(),
      stroke: vi.fn(),
      createLinearGradient: vi.fn(() => ({ addColorStop: vi.fn() })),
      measureText: vi.fn(() => ({ width: 50 })),
    } as unknown as CanvasRenderingContext2D)
  })

  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('wires sidebar action buttons and disposes OrbitControls, GridHelper, ArrowHelper, and canvas on unmount', async () => {
    const wrapper = mount(Warehouse3D, { global: { stubs } })
    await nextTick()

    const liveBtn = wrapper.findAll('button').find(b => b.text().includes('查看实时视频'))!
    const historyBtn = wrapper.findAll('button').find(b => b.text().includes('查看历史录像'))!
    await liveBtn.trigger('click')
    await historyBtn.trigger('click')
    expect(state.routerPush).toHaveBeenNthCalledWith(1, '/cameras')
    expect(state.routerPush).toHaveBeenNthCalledWith(2, '/alerts')

    expect(state.rendererDom?.parentNode).not.toBeNull()
    expect(state.gridDisposes.length).toBeGreaterThanOrEqual(2)
    expect(state.arrowDisposes.length).toBeGreaterThanOrEqual(6)

    wrapper.unmount()

    expect(state.controlsDispose).toHaveBeenCalledTimes(1)
    expect(state.rendererDispose).toHaveBeenCalledTimes(1)
    expect(state.rendererDom?.parentNode).toBeNull()
    for (const fn of state.gridDisposes) expect(fn).toHaveBeenCalled()
    for (const fn of state.arrowDisposes) expect(fn).toHaveBeenCalled()
  })
})
