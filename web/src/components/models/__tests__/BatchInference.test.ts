import { mount, flushPromises } from '@vue/test-utils'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { message } from 'ant-design-vue'

import BatchInference from '../BatchInference.vue'
import { batchInference } from '../../../api'

vi.mock('../../../api', () => ({
  batchInference: vi.fn(),
}))

vi.mock('@ant-design/icons-vue', () => ({
  ExperimentOutlined: { template: '<span />' },
}))

vi.mock('ant-design-vue', () => ({
  Collapse: Object.assign(
    { template: '<div><slot /></div>' },
    { Panel: { template: '<div><slot name="header" /><slot /></div>' } },
  ),
  Form: Object.assign(
    { template: '<form><slot /></form>' },
    { Item: { props: ['label'], template: '<label><span>{{ label }}</span><slot /></label>' } },
  ),
  Select: {
    props: ['value', 'options'],
    emits: ['update:value'],
    template: '<select :value="value" @change="$emit(\'update:value\', $event.target.value)"><option v-for="opt in options" :key="opt.value" :value="opt.value">{{ opt.label }}</option></select>',
  },
  Button: {
    emits: ['click'],
    template: '<button type="button" @click="$emit(\'click\', $event)"><slot name="icon" /><slot /></button>',
  },
  Table: {
    props: ['columns', 'dataSource'],
    template: `
      <div class="batch-results">
        <div v-for="record in dataSource" :key="record.path" class="result-row" :data-path="record.path">
          <span v-for="col in columns" :key="col.key" :data-col="col.key">
            <slot name="bodyCell" :column="col" :record="record" />
          </span>
        </div>
      </div>
    `,
  },
  Tag: { props: ['color'], template: '<span class="ant-tag" :data-color="color"><slot /></span>' },
  message: {
    success: vi.fn(),
    warning: vi.fn(),
    error: vi.fn(),
  },
}))

describe('BatchInference placeholder and detection_failed rendering', () => {
  beforeEach(() => {
    vi.mocked(batchInference).mockReset()
    vi.mocked(message.success).mockReset()
    vi.mocked(message.warning).mockReset()
    vi.mocked(message.error).mockReset()
  })

  it('uses valid relative data-root placeholder examples and displays allowed-root guidance', () => {
    const wrapper = mount(BatchInference, {
      props: { cameras: [{ camera_id: 'cam_01', name: 'Cam 1' }] },
    })

    const textarea = wrapper.get('textarea')
    const placeholder = textarea.attributes('placeholder') || ''
    expect(placeholder).not.toContain('/path/to/image')
    expect(placeholder).toContain('data/baselines/')
    expect(placeholder).toContain('data/alerts/')
    expect(placeholder).toContain('data/validation/')
    expect(wrapper.get('[data-test="batch-allowed-roots-hint"]').text()).toContain('data/baselines/...')
    wrapper.unmount()
  })

  it('renders detection_failed and error entries clearly instead of normal 0.0 scores', async () => {
    vi.mocked(batchInference).mockResolvedValue({
      total: 3,
      scored: 1,
      results: [
        { path: 'data/baselines/cam_01/default/v001/ok.jpg', score: 0.1234, is_anomalous: false },
        { path: 'data/alerts/a1/fail.jpg', score: 0, is_anomalous: false, detection_failed: true },
        { path: 'data/validation/cam_01/missing.jpg', error: '文件路径不允许或不存在' },
      ],
    })

    const wrapper = mount(BatchInference, {
      props: { cameras: [{ camera_id: 'cam_01', name: 'Cam 1' }] },
    })

    await wrapper.get('select').setValue('cam_01')
    await wrapper.get('textarea').setValue([
      'data/baselines/cam_01/default/v001/ok.jpg',
      'data/alerts/a1/fail.jpg',
      'data/validation/cam_01/missing.jpg',
    ].join('\n'))
    await wrapper.get('button').trigger('click')
    await flushPromises()

    const okRow = wrapper.get('[data-path="data/baselines/cam_01/default/v001/ok.jpg"]')
    expect(okRow.text()).toContain('0.1234')
    expect(okRow.text()).toContain('正常')

    const failedRow = wrapper.get('[data-path="data/alerts/a1/fail.jpg"]')
    expect(failedRow.text()).toContain('推理失败')
    expect(failedRow.text()).toContain('detection_failed')
    expect(failedRow.text()).not.toContain('0.0000')
    expect(failedRow.text()).not.toContain('正常')

    const errRow = wrapper.get('[data-path="data/validation/cam_01/missing.jpg"]')
    expect(errRow.text()).toContain('推理失败')
    expect(errRow.text()).toContain('文件路径不允许或不存在')

    expect(message.warning).toHaveBeenCalledWith(expect.stringContaining('失败 2 张'))
    wrapper.unmount()
  })
})
