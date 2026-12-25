import { mount } from '@vue/test-utils'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { nextTick } from 'vue'

import ZoneEditor from '../ZoneEditor.vue'
import type { CameraZone } from '../../types/api'

vi.mock('../cameras/SurfaceOverlay.vue', () => ({
  default: {
    name: 'SurfaceOverlay',
    props: ['cameraId', 'media', 'controls', 'fit'],
    template: '<div data-test="surface-overlay" :data-fit="fit" />',
  },
}))

const antStubs = {
  'a-space': { template: '<div><slot /></div>' },
  'a-button': {
    emits: ['click'],
    template: '<button type="button" @click="$emit(\'click\', $event)"><slot /></button>',
  },
  'a-select': {
    props: ['value'],
    emits: ['update:value'],
    template: '<select :value="value" @change="$emit(\'update:value\', $event.target.value)"><slot /></select>',
  },
  'a-select-option': {
    props: ['value'],
    template: '<option :value="value"><slot /></option>',
  },
  'a-tag': { template: '<span><slot /></span>' },
}

describe('ZoneEditor', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('normalizes legacy backend polygon tuples and syncs async modelValue updates', async () => {
    const legacyZone = {
      zone_id: 'zone_legacy',
      zone_type: 'include',
      polygon: [[10.4, 20.6], [200, 20], [200, 150]],
    } as unknown as CameraZone

    const wrapper = mount(ZoneEditor, {
      props: {
        modelValue: [legacyZone],
        imageSrc: '/api/cameras/cam1/snapshot',
        cameraId: 'cam1',
        width: 1920,
        height: 1080,
      },
      global: { stubs: antStubs },
    })

    await nextTick()
    const polygon = wrapper.get('svg polygon')
    expect(polygon.attributes('points')).toBe('10,21 200,20 200,150')
    expect(wrapper.get('svg').attributes('viewBox')).toBe('0 0 1920 1080')
    expect(wrapper.get('svg').attributes('preserveAspectRatio')).toBe('xMidYMid meet')
    expect(wrapper.get('[data-test="surface-overlay"]').attributes('data-fit')).toBe('contain')

    // Async update from parent (e.g. camera switch) must sync internal zones
    await wrapper.setProps({
      modelValue: [
        {
          zone_id: 'zone_next',
          zone_type: 'exclude',
          vertices: [{ x: 50, y: 60 }, { x: 150, y: 60 }, { x: 150, y: 160 }],
        },
      ],
    })
    await nextTick()
    expect(wrapper.get('svg polygon').attributes('points')).toBe('50,60 150,60 150,160')
    wrapper.unmount()
  })

  it('measures native snapshot dimensions on image load and emits image-load', async () => {
    const wrapper = mount(ZoneEditor, {
      props: {
        modelValue: [],
        imageSrc: '/api/cameras/cam1/snapshot',
        width: 640,
        height: 480,
      },
      global: { stubs: antStubs },
    })

    const img = wrapper.get('img.editor-bg')
    Object.defineProperty(img.element, 'naturalWidth', { value: 1920, configurable: true })
    Object.defineProperty(img.element, 'naturalHeight', { value: 1080, configurable: true })
    await img.trigger('load')

    expect(wrapper.get('svg').attributes('viewBox')).toBe('0 0 1920 1080')
    expect(wrapper.emitted('image-load')).toEqual([[{ width: 1920, height: 1080 }]])
    wrapper.unmount()
  })

  it('rounds dragged vertex coordinates to integers and cleans up document listeners on unmount', async () => {
    const removeSpy = vi.spyOn(document, 'removeEventListener')
    const wrapper = mount(ZoneEditor, {
      props: {
        modelValue: [
          {
            zone_id: 'z1',
            zone_type: 'include',
            vertices: [
              { x: 100, y: 100 },
              { x: 300, y: 100 },
              { x: 300, y: 300 },
            ],
          },
        ],
        width: 1920,
        height: 1080,
      },
      global: { stubs: antStubs },
    })

    const svg = wrapper.get('svg')
    vi.spyOn(svg.element, 'getBoundingClientRect').mockReturnValue({
      left: 0,
      top: 0,
      width: 960,
      height: 540,
      right: 960,
      bottom: 540,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    })

    const circle = wrapper.findAll('svg circle')[0]!
    await circle.trigger('mousedown', { clientX: 50, clientY: 50 })
    document.dispatchEvent(new MouseEvent('mousemove', { clientX: 53.3, clientY: 54.7 }))
    document.dispatchEvent(new MouseEvent('mouseup'))
    await nextTick()

    const emitted = wrapper.emitted('update:modelValue')
    expect(emitted).toBeTruthy()
    const updated = emitted!.at(-1)![0] as CameraZone[]
    const v0 = updated[0]!.vertices[0]!
    expect(Number.isInteger(v0.x)).toBe(true)
    expect(Number.isInteger(v0.y)).toBe(true)
    expect(v0).toEqual({ x: 107, y: 109 })

    // Unmount mid-drag must remove listeners
    await circle.trigger('mousedown', { clientX: 50, clientY: 50 })
    removeSpy.mockClear()
    wrapper.unmount()
    expect(removeSpy).toHaveBeenCalledWith('mousemove', expect.any(Function))
    expect(removeSpy).toHaveBeenCalledWith('mouseup', expect.any(Function))
  })

  it('deduplicates trailing points when finishing drawing via double-click', async () => {
    const wrapper = mount(ZoneEditor, {
      props: {
        modelValue: [],
        width: 640,
        height: 480,
      },
      global: { stubs: antStubs },
    })

    const drawBtn = wrapper.findAll('button').find(b => b.text().includes('添加区域'))!
    await drawBtn.trigger('click')
    const clickArea = wrapper.get('.editor-click-area')
    vi.spyOn(clickArea.element, 'getBoundingClientRect').mockReturnValue({
      left: 0,
      top: 0,
      width: 640,
      height: 480,
      right: 640,
      bottom: 480,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    })

    clickArea.element.dispatchEvent(new MouseEvent('click', { clientX: 10, clientY: 10, detail: 1, bubbles: true }))
    clickArea.element.dispatchEvent(new MouseEvent('click', { clientX: 100, clientY: 10, detail: 1, bubbles: true }))
    clickArea.element.dispatchEvent(new MouseEvent('click', { clientX: 100, clientY: 100, detail: 1, bubbles: true }))
    // Second click of a dblclick has detail=2 -> ignored; identical repeat also deduped
    clickArea.element.dispatchEvent(new MouseEvent('click', { clientX: 100, clientY: 100, detail: 2, bubbles: true }))
    clickArea.element.dispatchEvent(new MouseEvent('dblclick', { clientX: 100, clientY: 100, detail: 2, bubbles: true }))
    await nextTick()

    const emitted = wrapper.emitted('update:modelValue')
    expect(emitted).toBeTruthy()
    const created = (emitted!.at(-1)![0] as CameraZone[])[0]!
    expect(created.vertices).toEqual([
      { x: 10, y: 10 },
      { x: 100, y: 10 },
      { x: 100, y: 100 },
    ])
    wrapper.unmount()
  })
})
