<template>
  <div v-if="open" class="modal-backdrop" @click.self="$emit('close')">
    <div class="modal-card">
      <header class="modal-head">
        <div>
          <h2>下载视频（带掩码）</h2>
          <p>设置导出视频的帧率与分辨率</p>
        </div>
        <button class="icon-btn" type="button" aria-label="关闭" @click="$emit('close')">×</button>
      </header>
      <div class="modal-body">
        <label class="field">
          <span>导出帧率（帧/秒）</span>
          <input v-model.number="draft.fps" type="number" min="1" max="60" step="1" />
          <small>默认使用当前设置的帧率（{{ settings.fps }} fps）。</small>
        </label>
        <label class="field">
          <span>导出分辨率</span>
          <select v-model.number="draft.resolution">
            <option :value="240">240P</option>
            <option :value="360">360P</option>
            <option :value="480">480P</option>
            <option :value="720">720P</option>
            <option :value="1080">1080P</option>
          </select>
          <small>默认使用当前设置的分辨率（{{ settings.resolution }}P）；按短边缩放并保持原始宽高比。</small>
        </label>
      </div>
      <footer class="modal-foot">
        <button class="btn ghost" type="button" @click="$emit('close')">取消</button>
        <button class="btn primary" type="button" @click="confirm">开始导出</button>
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
const emit = defineEmits(['close', 'confirm'])

const draft = reactive({ fps: 6, resolution: 480 })

watch(
  () => props.open,
  (open) => {
    if (open) {
      draft.fps = props.settings.fps
      draft.resolution = props.settings.resolution
    }
  },
  { immediate: true },
)

function confirm() {
  const fps = Math.min(60, Math.max(1, Number(draft.fps) || props.settings.fps || 6))
  const resolution = Number(draft.resolution) || props.settings.resolution || 480
  emit('confirm', { fps, resolution })
}
</script>
