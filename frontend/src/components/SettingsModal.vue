<template>
  <div v-if="open" class="modal-backdrop" @click.self="$emit('close')">
    <div class="modal-card">
      <header class="modal-head">
        <div>
          <h2>传输设置</h2>
          <p>控制前端向推理后端发送视频帧的方式</p>
        </div>
        <button class="icon-btn" type="button" aria-label="关闭" @click="$emit('close')">×</button>
      </header>
      <div class="modal-body">
        <label class="field">
          <span>发送帧率（帧/秒）</span>
          <input v-model.number="draft.fps" type="number" min="1" max="30" step="1" />
          <small>默认 10 帧/秒，前端按该帧率抽帧后逐帧发送。</small>
        </label>
        <label class="field">
          <span>发送帧分辨率</span>
          <select v-model.number="draft.resolution">
            <option :value="240">240P</option>
            <option :value="360">360P</option>
            <option :value="480">480P（默认）</option>
            <option :value="720">720P</option>
            <option :value="1080">1080P</option>
          </select>
          <small>超过原分辨率时保持原分辨率；仅降低短边尺寸。</small>
        </label>
        <label class="field">
          <span>领先帧数</span>
          <input v-model.number="draft.lead" type="number" min="1" max="12" step="1" />
          <small>默认 3 帧。后端返回第 t 帧后，前端最多发送到第 t + 领先帧数 帧。</small>
        </label>
      </div>
      <footer class="modal-foot">
        <button class="btn ghost" type="button" @click="$emit('close')">取消</button>
        <button class="btn primary" type="button" @click="apply">应用并重置会话</button>
      </footer>
    </div>
  </div>
</template>

<script setup>
import { reactive, watch } from 'vue'

const props = defineProps({
  open: { type: Boolean, default: false },
  settings: { type: Object, required: true },
})
const emit = defineEmits(['close', 'apply'])

const draft = reactive({ fps: 10, resolution: 480, lead: 3 })

watch(
  () => props.open,
  (open) => {
    if (open) {
      draft.fps = props.settings.fps
      draft.resolution = props.settings.resolution
      draft.lead = props.settings.lead
    }
  },
  { immediate: true },
)

function apply() {
  const fps = Math.min(30, Math.max(1, Number(draft.fps) || 10))
  const lead = Math.min(12, Math.max(1, Number(draft.lead) || 3))
  const resolution = Number(draft.resolution) || 480
  emit('apply', { fps, resolution, lead })
}
</script>
