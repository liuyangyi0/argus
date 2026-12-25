import { mount, flushPromises } from '@vue/test-utils'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import AnnotationOverlay from '../AnnotationOverlay.vue'
import { saveAnnotations } from '../../api/alerts'

vi.mock('../../api/alerts', () => ({
  saveAnnotations: vi.fn().mockResolvedValue({}),
}))

vi.mock('ant-design-vue', () => ({
  message: { success: vi.fn(), error: vi.fn() },
}))

const stubs = {
  'a-select': { props: ['value'], template: '<select><slot /></select>' },
  'a-select-option': { props: ['value'], template: '<option :value="value"><slot /></option>' },
  'a-button': {
    emits: ['click'],
    template: '<button type="button" @click="$emit(\'click\', $event)"><slot /></button>',
  },
}

describe('AnnotationOverlay drag lifecycle and coordinate scaling', () => {
  beforeEach(() => {
    vi.mocked(saveAnnotations).mockClear()
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      clearRect: vi.fn(),
      strokeRect: vi.fn(),
      fillRect: vi.fn(),
      fillText: vi.fn(),
      setLineDash: vi.fn(),
      strokeStyle: '',
      fillStyle: '',
      lineWidth: 1,
      font: '',
    } as unknown as CanvasRenderingContext2D)
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('completes drawing on window mouseup outside canvas and submits native image coordinates', async () => {
    const wrapper = mount(AnnotationOverlay, {
      props: { width: 1920, height: 1080, alertId: 'alert-9', cameraId: 'cam_01' },
      global: { stubs },
    })

    const canvas = wrapper.get('canvas')
    vi.spyOn(canvas.element, 'getBoundingClientRect').mockReturnValue({
      left: 0, top: 0, right: 480, bottom: 270, width: 480, height: 270, x: 0, y: 0,
      toJSON: () => ({}),
    })

    // Drag across CSS pixels (25, 25) -> (125, 125) on 480x270 view of 1920x1080 image (4x scale)
    await canvas.trigger('mousedown', { clientX: 25, clientY: 25 })
    await canvas.trigger('mousemove', { clientX: 125, clientY: 125 })

    // Release mouse OUTSIDE the canvas (only window receives mouseup)
    window.dispatchEvent(new MouseEvent('mouseup'))
    await flushPromises()

    // Subsequent mousemove must NOT still be drawing
    await canvas.trigger('mousemove', { clientX: 400, clientY: 200 })

    const submitBtn = wrapper.findAll('button').find(b => b.text().includes('提交'))!
    expect(submitBtn.text()).toContain('(1)')
    await submitBtn.trigger('click')
    await flushPromises()

    expect(saveAnnotations).toHaveBeenCalledWith('alert-9', [
      { x: 100, y: 100, width: 400, height: 400, label: 'anomaly' },
    ])
    wrapper.unmount()
  })

  it('detaches window mouseup listener on unmount during an active drag', async () => {
    const removeSpy = vi.spyOn(window, 'removeEventListener')
    const wrapper = mount(AnnotationOverlay, {
      props: { width: 1920, height: 1080, alertId: 'alert-9', cameraId: 'cam_01' },
      global: { stubs },
    })

    const canvas = wrapper.get('canvas')
    vi.spyOn(canvas.element, 'getBoundingClientRect').mockReturnValue({
      left: 0, top: 0, right: 480, bottom: 270, width: 480, height: 270, x: 0, y: 0,
      toJSON: () => ({}),
    })
    await canvas.trigger('mousedown', { clientX: 10, clientY: 10 })
    wrapper.unmount()

    expect(removeSpy).toHaveBeenCalledWith('mouseup', expect.any(Function))
  })
})
