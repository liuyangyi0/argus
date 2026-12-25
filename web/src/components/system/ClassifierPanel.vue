<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import {
  Card, Tag, Switch, Button, Tooltip, Space, Typography, message, Alert, Empty,
  Input, Segmented, Popconfirm,
} from 'ant-design-vue'
import { ReloadOutlined, EditOutlined, SaveOutlined, CloseOutlined, PlusOutlined } from '@ant-design/icons-vue'

import {
  getClassifierConfig,
  toggleModule,
  updateClassifierVocabulary,
  type ClassifierConfigPayload,
} from '../../api'
import { useAuthStore } from '../../stores/useAuthStore'
import { extractErrorMessage } from '../../utils/error'
import { notifyModuleToggleResult, type ModuleToggleFeedback } from '../../utils/moduleToggleFeedback'
import AuxiliaryRuntimeStatus from './AuxiliaryRuntimeStatus.vue'

defineOptions({ name: 'ClassifierPanel' })

const auth = useAuthStore()
const canManage = computed(() => auth.hasRole(['admin', 'engineer']))

type Bucket = 'high' | 'low' | 'suppress' | 'neutral'

interface DraftEntry {
  label: string
  bucket: Bucket
}

const cfg = ref<ClassifierConfigPayload | null>(null)
const loading = ref(false)
const toggling = ref(false)
const saving = ref(false)
const error = ref<string | null>(null)
const toggleFeedback = ref<ModuleToggleFeedback | null>(null)

// Edit mode state
const editing = ref(false)
const draft = ref<DraftEntry[]>([])
const newLabel = ref('')

async function load() {
  loading.value = true
  error.value = null
  try {
    cfg.value = await getClassifierConfig()
  } catch (e) {
    error.value = extractErrorMessage(e, '加载分类器配置失败')
    cfg.value = null
  } finally {
    loading.value = false
  }
}

async function handleToggle(checked: string | number | boolean) {
  if (!canManage.value || !cfg.value || toggling.value || loading.value) return
  const next = Boolean(checked)
  toggling.value = true
  try {
    const result = await toggleModule('classifier.enabled', next)
    cfg.value.enabled = next
    toggleFeedback.value = notifyModuleToggleResult('分类器', next, result)
    // Re-fetch so runtime counters reflect the new state.
    await load()
  } catch (e) {
    message.error(extractErrorMessage(e, '切换失败'))
    toggleFeedback.value = { type: 'warning', message: '切换请求失败，运行时状态尚未确认；请刷新后核验，不要将当前开关视为实际加载状态。' }
    await load()
  } finally {
    toggling.value = false
  }
}

// Vocabulary is bucketed into 4 groups so operators can see at a glance
// which labels escalate severity, which get suppressed, and which sit
// in the neutral middle. A label may appear in at most one bucket —
// the precedence order is high → low → suppressed → neutral.
interface LabelBucket {
  key: Bucket
  label: string
  color: string
  labels: string[]
}

const buckets = computed<LabelBucket[]>(() => {
  if (!cfg.value) return []
  const high = new Set(cfg.value.high_risk_labels)
  const low = new Set(cfg.value.low_risk_labels)
  const suppress = new Set(cfg.value.suppress_labels)
  const neutral: string[] = []
  const highList: string[] = []
  const lowList: string[] = []
  const suppressList: string[] = []
  for (const label of cfg.value.vocabulary) {
    if (high.has(label)) highList.push(label)
    else if (low.has(label)) lowList.push(label)
    else if (suppress.has(label)) suppressList.push(label)
    else neutral.push(label)
  }
  for (const label of high) if (!cfg.value.vocabulary.includes(label)) highList.push(label)
  for (const label of low) if (!cfg.value.vocabulary.includes(label)) lowList.push(label)
  for (const label of suppress) if (!cfg.value.vocabulary.includes(label)) suppressList.push(label)

  return [
    { key: 'high', label: '高风险（触发严重度上调）', color: 'red', labels: highList },
    { key: 'low', label: '低风险', color: 'orange', labels: lowList },
    { key: 'suppress', label: '抑制区域', color: 'purple', labels: suppressList },
    { key: 'neutral', label: '中性识别', color: 'default', labels: neutral },
  ]
})

const BUCKET_OPTIONS: { label: string; value: Bucket }[] = [
  { label: '高风险', value: 'high' },
  { label: '低风险', value: 'low' },
  { label: '抑制', value: 'suppress' },
  { label: '中性', value: 'neutral' },
]

function enterEdit() {
  if (!canManage.value || !cfg.value) return
  // Preserve the visual order: high / low / suppress / neutral, then by
  // insertion order within each bucket.
  const ordered: DraftEntry[] = []
  for (const bucket of buckets.value) {
    for (const label of bucket.labels) {
      ordered.push({ label, bucket: bucket.key })
    }
  }
  draft.value = ordered
  newLabel.value = ''
  editing.value = true
}

function cancelEdit() {
  editing.value = false
  draft.value = []
  newLabel.value = ''
}

function addLabel() {
  const label = newLabel.value.trim()
  if (!label) return
  if (draft.value.some(d => d.label === label)) {
    message.warning(`"${label}" 已在词表中`)
    return
  }
  draft.value.push({ label, bucket: 'neutral' })
  newLabel.value = ''
}

function removeLabel(label: string) {
  draft.value = draft.value.filter(d => d.label !== label)
}

function setBucket(label: string, bucket: Bucket) {
  const entry = draft.value.find(d => d.label === label)
  if (entry) entry.bucket = bucket
}

async function saveDraft() {
  if (!canManage.value) return
  if (draft.value.length === 0) {
    message.warning('词表不能为空')
    return
  }
  saving.value = true
  try {
    const vocabulary = draft.value.map(d => d.label)
    const high_risk_labels = draft.value.filter(d => d.bucket === 'high').map(d => d.label)
    const low_risk_labels = draft.value.filter(d => d.bucket === 'low').map(d => d.label)
    const suppress_labels = draft.value.filter(d => d.bucket === 'suppress').map(d => d.label)
    const result: any = await updateClassifierVocabulary({
      vocabulary, high_risk_labels, low_risk_labels, suppress_labels,
    })
    const pushed = result?.pipelines_updated ?? 0
    message.success(pushed > 0
      ? `词表已保存，已推送到 ${pushed} 路管线`
      : '词表已保存（当前无运行中管线）')
    editing.value = false
    await load()
  } catch (e) {
    message.error(extractErrorMessage(e, '保存失败'))
  } finally {
    saving.value = false
  }
}

onMounted(load)
</script>

<template>
  <Card :loading="loading && !cfg" :bordered="false">
    <template #title>
      <Space>
        <span>AI 异物分类器</span>
        <Tag v-if="cfg" :color="cfg.enabled ? 'green' : 'default'">
          {{ cfg.enabled ? '配置已启用' : '配置已关闭' }}
        </Tag>
      </Space>
    </template>
    <template #extra>
      <Button size="small" :loading="loading" :disabled="toggling" @click="load">
        <template #icon><ReloadOutlined /></template>
        刷新
      </Button>
    </template>

    <Alert v-if="error" type="error" :message="error" show-icon style="margin-bottom: 16px" />
    <Alert v-if="toggleFeedback" :type="toggleFeedback.type" :message="toggleFeedback.message" show-icon style="margin-bottom: 16px" />

    <div v-if="cfg" class="classifier-panel">
      <!-- Master toggle + runtime status -->
      <div class="panel-section">
        <div class="toggle-row">
          <div class="toggle-info">
            <Typography.Text strong>启用分类器</Typography.Text>
            <Typography.Text type="secondary" style="font-size: 12px">
              YOLO-World 开放词表模型，对异常区域做二次识别
            </Typography.Text>
          </div>
          <Switch
            :checked="cfg.enabled"
            :loading="toggling"
            :disabled="!canManage || loading || saving"
            @update:checked="handleToggle"
          />
        </div>
        <AuxiliaryRuntimeStatus label="分类器" :enabled="cfg.enabled" :runtime="cfg.runtime" />
      </div>

      <!-- Model + threshold summary -->
      <div class="panel-section">
        <Typography.Text strong>模型配置</Typography.Text>
        <div class="kv-grid">
          <div class="kv-row">
            <span class="k">模型</span>
            <span class="v"><code>{{ cfg.model_name }}</code></span>
          </div>
          <div class="kv-row">
            <span class="k">推理阈值</span>
            <Tooltip title="仅异常分数高于此值的区域才会调用分类器">
              <span class="v">{{ cfg.min_anomaly_score_to_classify.toFixed(2) }}</span>
            </Tooltip>
          </div>
          <div v-if="cfg.custom_vocabulary_path" class="kv-row">
            <span class="k">自定义词表</span>
            <span class="v"><code>{{ cfg.custom_vocabulary_path }}</code></span>
          </div>
        </div>
      </div>

      <!-- Vocabulary -->
      <div class="panel-section">
        <div class="vocab-header">
          <Typography.Text strong>
            识别词表 ({{ editing ? draft.length : cfg.vocabulary.length }} 词)
          </Typography.Text>
          <Space v-if="canManage && !editing">
            <Button size="small" @click="enterEdit">
              <template #icon><EditOutlined /></template>
              编辑
            </Button>
          </Space>
          <Space v-else-if="canManage && editing">
            <Button size="small" @click="cancelEdit" :disabled="saving">
              <template #icon><CloseOutlined /></template>
              取消
            </Button>
            <Button size="small" type="primary" :loading="saving" @click="saveDraft">
              <template #icon><SaveOutlined /></template>
              保存并热推送
            </Button>
          </Space>
        </div>

        <!-- View mode: bucketed tags -->
        <div v-if="!editing">
          <div v-for="bucket in buckets" :key="bucket.key" class="bucket">
            <div class="bucket-hd">
              <Tag :color="bucket.color">{{ bucket.label }}</Tag>
              <span class="bucket-count">{{ bucket.labels.length }}</span>
            </div>
            <div v-if="bucket.labels.length > 0" class="bucket-labels">
              <Tag
                v-for="label in bucket.labels"
                :key="bucket.key + ':' + label"
                :color="bucket.color"
                class="bucket-tag"
              >{{ label }}</Tag>
            </div>
            <span
              v-else
              class="bucket-empty"
            >（无{{ bucket.label.split('（')[0] }}标签）</span>
          </div>
        </div>

        <!-- Edit mode: one row per label with bucket selector + delete -->
        <div v-else class="edit-list">
          <Typography.Text type="secondary" style="font-size: 12px; display: block; margin-bottom: 8px">
            保存后立刻通过 PUT /api/config/classifier/vocabulary 推送到所有运行中管线，无需重启。本次修改仅作用于内存配置，持久化需要额外的"保存配置"操作。
          </Typography.Text>
          <div
            v-for="entry in draft"
            :key="entry.label"
            class="edit-row"
          >
            <Tag class="edit-row-label">{{ entry.label }}</Tag>
            <Segmented
              :options="BUCKET_OPTIONS"
              :value="entry.bucket"
              @update:value="(v: string | number | boolean) => setBucket(entry.label, v as Bucket)"
              size="small"
            />
            <Popconfirm
              title="从词表移除该标签？"
              ok-text="移除"
              cancel-text="取消"
              @confirm="removeLabel(entry.label)"
            >
              <Button size="small" type="text" danger>
                <template #icon><CloseOutlined /></template>
              </Button>
            </Popconfirm>
          </div>
          <div class="edit-add-row">
            <Input
              v-model:value="newLabel"
              placeholder="新增标签，如 wrench / pipe_fragment"
              size="small"
              @pressEnter="addLabel"
              style="max-width: 280px"
            />
            <Button size="small" type="dashed" @click="addLabel" :disabled="!newLabel.trim()">
              <template #icon><PlusOutlined /></template>
              添加
            </Button>
          </div>
          <Empty
            v-if="draft.length === 0"
            description="词表为空，请至少添加一个标签"
            style="padding: 16px"
          />
        </div>
      </div>
    </div>
  </Card>
</template>

<style scoped>
.classifier-panel {
  display: flex;
  flex-direction: column;
  gap: 20px;
}
.panel-section {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.toggle-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
}
.toggle-info {
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.kv-grid {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 10px 14px;
  background: var(--argus-card-bg-solid, rgba(0,0,0,0.02));
  border-radius: 6px;
}
.kv-row {
  display: flex;
  justify-content: space-between;
  font-size: 13px;
}
.kv-row .k {
  color: var(--argus-text-muted);
}
.kv-row .v {
  color: var(--argus-text);
}
.kv-row .v code {
  font-size: 12px;
  background: var(--argus-code-bg, rgba(0,0,0,0.04));
  padding: 1px 6px;
  border-radius: 3px;
}
.bucket {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 8px 0;
  border-bottom: 1px dashed var(--argus-border, #f0f0f0);
}
.bucket:last-child {
  border-bottom: none;
}
.bucket-hd {
  display: flex;
  align-items: center;
  gap: 8px;
}
.bucket-count {
  font-size: 11px;
  color: var(--argus-text-muted);
}
.bucket-labels {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}
.bucket-tag {
  margin: 0 !important;
  font-size: 11px;
}
.bucket-empty {
  font-size: 11px;
  color: var(--argus-text-muted);
  padding: 2px 0;
}

.vocab-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
}
.edit-list {
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.edit-row {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 6px 8px;
  border-radius: 4px;
  transition: background .15s;
}
.edit-row:hover {
  background: rgba(59, 130, 246, 0.04);
}
.edit-row-label {
  min-width: 140px;
  margin: 0 !important;
  font-family: var(--argus-mono, monospace);
  font-size: 12px;
}
.edit-add-row {
  display: flex;
  gap: 8px;
  align-items: center;
  padding: 8px 8px 0;
  border-top: 1px dashed var(--argus-border, #f0f0f0);
  margin-top: 8px;
}
</style>
