<template>
  <div class="app">
    <header class="topbar">
      <div class="brand">
        <span class="brand-mark"></span>
        <div>
          <h1>SAM 2.1 / SAM 3 视频目标分割演示</h1>
          <p>交互式流式推理 · 小组记忆优化方案对比</p>
        </div>
      </div>
      <div class="top-actions">
        <span class="conn-badge" :class="{ online: wsConnected, busy: ['warming', 'running', 'preparing'].includes(phase) }">
          {{ wsConnected ? '已连接' : '未连接' }}
        </span>
        <button class="btn ghost" type="button" @click="showSettings = true">设置</button>
      </div>
    </header>

    <main class="workspace">
      <section class="stage-column">
        <div v-if="!videoFile" class="dropzone" @click="chooseFile">
          <div class="drop-icon"></div>
          <h2>拖拽视频到这里，或点击选择文件</h2>
          <p>支持 MP4 / WebM 等常见视频格式。前端按设定帧率抽帧，仅将降采样后的帧通过 WebSocket 发送给后端。</p>
          <button class="btn primary" type="button" @click.stop="chooseFile">选择视频</button>
        </div>

        <template v-else>
          <div class="stage-card">
            <div class="stage-frame" :style="{ aspectRatio: frameAspect }">
              <video
                ref="visibleVideo"
                class="stage-video"
                :src="videoUrl"
                muted
                playsinline
                preload="auto"
                @loadedmetadata="onVisibleMetadata"
                @ended="onVideoEnded"
              ></video>
              <canvas
                ref="overlayCanvas"
                class="stage-overlay"
                :class="{ interactive: overlayInteractive, editing: phase === 'editing' }"
                @pointerdown="onCanvasPointerDown"
                @pointermove="onCanvasPointerMove"
                @pointerup="onCanvasPointerUp"
                @pointercancel="onCanvasPointerUp"
                @pointerleave="onCanvasPointerLeave"
              ></canvas>
              <div v-if="phase === 'preparing'" class="stage-cover">正在载入视频…</div>
              <div v-if="phase === 'warming'" class="stage-badge">{{ warmingText }}</div>
              <div class="stage-meta">
                {{ originalWidth }}×{{ originalHeight }} → {{ captureWidth }}×{{ captureHeight }}
                · {{ totalFrames }} 帧 @ {{ settings.fps }} fps
              </div>
            </div>

            <div class="timeline-bar">
              <button class="btn small" type="button" :disabled="phase !== 'done'" @click="togglePlay">
                {{ playing ? '暂停' : '播放' }}
              </button>
              <input
                class="timeline"
                type="range"
                min="0"
                :max="Math.max(0, totalFrames - 1)"
                step="1"
                :value="currentIndex"
                :disabled="!['running', 'done'].includes(phase) || totalFrames <= 1"
                @input="onSliderInput"
              />
              <span class="mono timeline-label">{{ timelineLabel }}</span>
            </div>

            <div class="stage-actions">
              <button class="btn small ghost" type="button" @click="chooseFile">更换视频</button>
              <button class="btn small ghost" type="button" :disabled="phase === 'preparing'" @click="resetSessionAndReconnect">
                重置会话
              </button>
              <span class="hint stage-hint">{{ stageHint }}</span>
            </div>

            <div v-if="phase === 'done'" class="download-bar">
              <button
                class="btn primary"
                type="button"
                :disabled="exportingVideo || exportingMasks"
                @click="showVideoDownload = true"
              >
                {{ exportingVideo ? `正在导出视频 ${exportProgress}%` : '下载视频（带掩码）' }}
              </button>
              <button
                class="btn ghost"
                type="button"
                :disabled="exportingMasks || exportingVideo"
                @click="downloadMasks"
              >
                {{ exportingMasks ? `正在导出掩码 ${masksExportProgress}%` : '下载掩码' }}
              </button>
              <span v-if="exportingVideo" class="hint">导出视频按原视频时长进行录制，请稍候。</span>
            </div>
          </div>
        </template>
      </section>

      <aside class="side-panel">
        <section class="panel-card">
          <h3>模型配置</h3>
          <label class="field">
            <span>基模</span>
            <select v-model="baseModel">
              <option v-for="item in baseModels" :key="item.value" :value="item.value">{{ item.label }}</option>
            </select>
          </label>
          <label class="field">
            <span>优化方案</span>
            <select v-model="scheme">
              <option v-for="item in schemes" :key="item.value" :value="item.value">{{ item.label }}</option>
            </select>
          </label>
          <div class="summary-line">
            传输：{{ settings.fps }} fps · {{ settings.resolution }}P · 领先 {{ settings.lead }} 帧
          </div>
          <button v-if="canRerun" class="btn primary wide" type="button" @click="rerunWithMask">
            用相同首帧掩码重新推理
          </button>
          <small v-if="canRerun" class="hint">
            当前基模或优化方案与上次推理不同，将新开会话并复用已确认的首帧掩码。
          </small>
        </section>

        <section class="panel-card">
          <h3>首帧提示</h3>
          <div class="prompt-tabs">
            <button
              v-for="item in promptModes"
              :key="item.value"
              class="tab-btn"
              :class="{ active: promptMode === item.value }"
              :disabled="!['empty', 'ready'].includes(phase)"
              type="button"
              @click="setPromptMode(item.value)"
            >
              {{ item.label }}
            </button>
          </div>

          <div v-if="promptMode === 'text'" class="prompt-body">
            <input
              v-model="textPrompt"
              class="text-input"
              type="text"
              placeholder="例如：person / red car / dog（建议英文）"
              :disabled="!['empty', 'ready'].includes(phase)"
            />
            <small class="hint">SAM3 会在首帧中分割文本描述对应置信度最高的目标。</small>
          </div>

          <div v-else-if="maskEditing" class="prompt-body">
            <div class="brush-tools">
              <button class="tool-btn" :class="{ active: !brushErase }" type="button" @click="brushErase = false">添加</button>
              <button class="tool-btn" :class="{ active: brushErase }" type="button" @click="brushErase = true">擦除</button>
              <label class="brush-size">笔刷 {{ brushSize }}<input v-model.number="brushSize" type="range" min="4" max="60" /></label>
            </div>
            <div class="brush-tools">
              <button class="btn small ghost" type="button" @click="restorePredictedMask">恢复预测掩码</button>
              <button class="btn small ghost" type="button" @click="clearMaskCanvas">清空</button>
            </div>
            <small class="hint">已显示 SAM3 预测掩码，可在画面上补画或擦除，确认后开始逐帧推理。</small>
          </div>

          <div v-else-if="promptMode === 'mask'" class="prompt-body">
            <div class="brush-tools">
              <button class="tool-btn" :class="{ active: !brushErase }" :disabled="phase !== 'ready'" type="button" @click="brushErase = false">添加</button>
              <button class="tool-btn" :class="{ active: brushErase }" :disabled="phase !== 'ready'" type="button" @click="brushErase = true">擦除</button>
              <label class="brush-size">笔刷 {{ brushSize }}<input v-model.number="brushSize" type="range" min="4" max="60" /></label>
            </div>
            <small class="hint">在首帧画面上涂出目标区域，然后点击“开始”让 SAM3 处理首帧。</small>
          </div>

          <div v-else class="prompt-body">
            <small class="hint">{{ promptMode === 'point' ? '在首帧画面上点击目标位置。' : '在首帧画面上按住并拖动绘制目标框。' }}</small>
            <div v-if="promptMode === 'point' && promptPoint" class="prompt-info">
              点坐标：{{ promptPoint[0] }}, {{ promptPoint[1] }}
            </div>
            <div v-if="promptMode === 'box' && promptBox" class="prompt-info">
              框坐标：{{ promptBox.map((v) => Math.round(v)).join(', ') }}
            </div>
          </div>

          <div class="prompt-actions">
            <button v-if="phase === 'ready'" class="btn primary wide" type="button" :disabled="!canStart" @click="startSession">
              开始
            </button>
            <button v-if="phase === 'editing'" class="btn success wide" type="button" :disabled="!maskHasContent" @click="confirmMask">
              确认首帧掩码并开始推理
            </button>
            <button v-if="phase === 'error' || phase === 'done'" class="btn ghost wide" type="button" @click="resetSessionAndReconnect">
              重新准备当前视频
            </button>
          </div>
        </section>

        <section class="panel-card status-card">
          <h3>运行状态 <span class="phase-text">{{ phaseLabel }}</span></h3>
          <div class="progress-track"><div class="progress-fill" :style="{ width: progressPercent + '%' }"></div></div>
          <div class="progress-meta">已收到掩码 {{ receivedCount }} / {{ Math.max(0, totalFrames) }} 帧</div>
          <div class="log-list">
            <div v-for="(item, index) in logs" :key="index" class="log-row" :class="item.kind">
              <span class="log-time">{{ item.time }}</span>
              <span class="log-text">{{ item.text }}</span>
            </div>
          </div>
        </section>
      </aside>
    </main>

    <SettingsModal :open="showSettings" :settings="settings" @close="showSettings = false" @apply="applySettings" />
    <VideoDownloadModal
      :open="showVideoDownload"
      :settings="settings"
      @close="showVideoDownload = false"
      @confirm="startMaskedVideoDownload"
    />

    <div v-if="dragActive" class="drag-overlay">
      <div class="drag-box">释放鼠标以导入视频</div>
    </div>

    <video ref="extractVideo" class="hidden-video" muted playsinline preload="auto"></video>
    <input ref="fileInput" class="hidden-input" type="file" accept="video/*" @change="onFileInput" />
  </div>
</template>

<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import SettingsModal from './components/SettingsModal.vue'
import VideoDownloadModal from './components/VideoDownloadModal.vue'
import {
  buildMasksZip,
  colorizeMaskBitmap,
  computeEvenExportSize,
  pickRecordingMime,
  sanitizeBaseName,
  triggerDownload,
} from './lib/exporting.js'
import { blobToBase64, decodePacket, encodePacket } from './lib/protocol.js'
import { FrameExtractor, waitForEvent } from './lib/videoFrames.js'
import { fixWebmDuration } from './lib/webm.js'

const baseModels = [
  { value: 'sam2_tiny', label: 'SAM2.1-Tiny' },
  { value: 'sam2_small', label: 'SAM2.1-Small' },
  { value: 'sam2_base', label: 'SAM2.1-Base' },
  { value: 'sam2_large', label: 'SAM2.1-Large' },
  { value: 'sam2_large_rcms', label: 'SAM2.1-Large + RCMS' },
  { value: 'sam3', label: 'SAM3' },
]
const schemes = [
  { value: 'base', label: 'Baseline' },
  { value: 'appearance', label: 'Lite' },
  { value: 'coverage', label: 'Coverage' },
  { value: 'coverage_emp', label: 'Coverage + EMP' },
  { value: 'hybrid_emp', label: 'Full' },
]
const promptModes = [
  { value: 'point', label: '点' },
  { value: 'box', label: '框' },
  { value: 'mask', label: '分割掩码' },
  { value: 'text', label: '自然语言' },
]
const palette = [
  [77, 208, 225],
  [255, 92, 122],
  [124, 255, 155],
  [255, 183, 77],
  [198, 120, 221],
  [97, 175, 239],
]
const phaseLabels = {
  empty: '等待视频',
  preparing: '准备中',
  ready: '等待开始',
  warming: '预热 / 首帧分割',
  editing: '编辑首帧掩码',
  running: '推理中',
  done: '已完成',
  error: '错误',
}

const settings = reactive({ fps: 6, resolution: 480, lead: 3 })
const showSettings = ref(false)
const baseModel = ref('sam2_small')
const scheme = ref('base')
const promptMode = ref('point')
const textPrompt = ref('')
const promptPoint = ref(null)
const promptBox = ref(null)
const brushErase = ref(false)
const brushSize = ref(16)
const maskHasContent = ref(false)
const phase = ref('empty')
const warmingText = ref('正在预热模型并分割首帧…')
const logs = ref([])
const wsConnected = ref(false)
const dragActive = ref(false)

const fileInput = ref(null)
const visibleVideo = ref(null)
const extractVideo = ref(null)
const overlayCanvas = ref(null)
const videoFile = ref(null)
const videoUrl = ref('')
const originalWidth = ref(0)
const originalHeight = ref(0)
const targetWidth = ref(0)
const targetHeight = ref(0)
const captureWidth = ref(0)
const captureHeight = ref(0)
const frameTimes = ref([])
const totalFrames = ref(0)
const duration = ref(0)
const currentIndex = ref(0)
const receivedCount = ref(0)
const playing = ref(false)
const runBaseModel = ref('')
const runScheme = ref('')
const hasConfirmedMask = ref(false)
const showVideoDownload = ref(false)
const exportingMasks = ref(false)
const exportingVideo = ref(false)
const masksExportProgress = ref(0)
const exportProgress = ref(0)

let confirmedMaskBlob = null
let ws = null
let wsGeneration = 0
let sessionToken = 0
let frameExtractor = null
let maskCanvas = null
let maskCtx = null
let tintCanvas = null
let tintCtx = null
let decodeCanvas = null
let decodeCtx = null
let overlayCtx = null
let masks = new Map()
let bitmaps = new Map()
let bitmapOrder = []
let nextSendIndex = 1
let highestReturned = 0
let pumpRunning = false
let pumpPromise = null
let endStreamSent = false
let firstPredictedBlob = null
let pointerState = null
let brushHover = null
let drawToken = 0
let maskLoadToken = 0
let rafId = 0
let exportRafId = 0

const frameAspect = computed(() => {
  if (!originalWidth.value || !originalHeight.value) return '16 / 9'
  return `${originalWidth.value} / ${originalHeight.value}`
})

const controlsLocked = computed(() => !['empty', 'ready'].includes(phase.value))
const promptLocked = computed(() => !['empty', 'ready'].includes(phase.value))
const maskEditing = computed(() => phase.value === 'editing')
const overlayInteractive = computed(() => ['ready', 'editing'].includes(phase.value))
const phaseLabel = computed(() => phaseLabels[phase.value] || phase.value)
const progressPercent = computed(() => {
  if (!totalFrames.value) return 0
  return Math.min(100, Math.round((receivedCount.value / totalFrames.value) * 100))
})
const canRerun = computed(() => {
  if (!videoFile.value || !hasConfirmedMask.value || !runBaseModel.value) return false
  return baseModel.value !== runBaseModel.value || scheme.value !== runScheme.value
})
const timelineLabel = computed(() => {
  const times = frameTimes.value
  const maxIndex = Math.max(0, times.length - 1)
  const idx = clamp(currentIndex.value, 0, maxIndex)
  const currentTime = times[idx] ?? 0
  const totalTime = duration.value || times[times.length - 1] || 0
  return `${idx} / ${maxIndex} · ${formatTime(currentTime)} / ${formatTime(totalTime)}`
})
const canStart = computed(() => {
  if (phase.value !== 'ready' || !wsConnected.value) return false
  if (promptMode.value === 'point') return Boolean(promptPoint.value)
  if (promptMode.value === 'box') {
    if (!promptBox.value) return false
    const [x0, y0, x1, y1] = promptBox.value
    return Math.abs(x1 - x0) >= 2 && Math.abs(y1 - y0) >= 2
  }
  if (promptMode.value === 'mask') return maskHasContent.value
  return textPrompt.value.trim().length > 0
})
const stageHint = computed(() => {
  if (phase.value === 'preparing') return '正在读取视频并发送首帧…'
  if (phase.value === 'ready') return '在画面上给出首帧提示，然后点击“开始”。'
  if (phase.value === 'warming') return '后端正在预热模型，并用 SAM3 分割首帧。'
  if (phase.value === 'editing') return '可擦除或添加掩码；确认后开始逐帧推理。'
  if (phase.value === 'running') return '后端每推理完一帧就回传一帧，前端同步推送后续帧。'
  if (phase.value === 'done') return '推理完成，可拖动进度条或点击播放回放。'
  if (phase.value === 'error') return '发生错误，可重新准备当前视频。'
  return ''
})

function log(text, kind = 'info') {
  const now = new Date()
  const time = now.toLocaleTimeString('zh-CN', { hour12: false })
  logs.value.push({ time, text, kind })
  if (logs.value.length > 150) logs.value.shift()
}

function phaseName(mode) {
  return promptModes.find((item) => item.value === mode)?.label || mode
}
function baseModelName(key) {
  return baseModels.find((item) => item.value === key)?.label || key
}
function schemeName(key) {
  return schemes.find((item) => item.value === key)?.label || key
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value))
}

function formatTime(seconds) {
  const value = Math.max(0, Number(seconds) || 0)
  const minutes = Math.floor(value / 60)
  const secs = Math.floor(value % 60)
  const tenths = Math.floor((value - Math.floor(value)) * 10)
  return `${String(minutes).padStart(2, '0')}:${String(secs).padStart(2, '0')}.${tenths}`
}

function buildInitialSchedule(durationSec, fps) {
  const times = [0]
  const step = 1 / Math.max(1, fps)
  let t = step
  while (t < durationSec - 1e-6) {
    times.push(Number(t.toFixed(6)))
    t += step
  }
  return times
}

function computeCaptureSize() {
  if (!originalWidth.value || !originalHeight.value) {
    captureWidth.value = 0
    captureHeight.value = 0
    return
  }
  const shortSide = Math.min(originalWidth.value, originalHeight.value)
  const scale = Math.min(1, settings.resolution / shortSide)
  captureWidth.value = Math.max(2, Math.round(originalWidth.value * scale))
  captureHeight.value = Math.max(2, Math.round(originalHeight.value * scale))
}

function updateScheduleForFps() {
  const current = frameTimes.value
  const sentCount = clamp(nextSendIndex, 1, Math.max(1, current.length))
  const prefix = current.slice(0, sentCount)
  if (!prefix.length) prefix.push(0)
  const lastTime = prefix[prefix.length - 1] ?? 0
  const step = 1 / Math.max(1, settings.fps)
  let t = lastTime + step
  while (t < duration.value - 1e-6) {
    prefix.push(Number(t.toFixed(6)))
    t += step
  }
  frameTimes.value = prefix
  totalFrames.value = prefix.length
  if (currentIndex.value > totalFrames.value - 1) {
    currentIndex.value = totalFrames.value - 1
  }
}

function indexForTime(time) {
  const times = frameTimes.value
  if (!times.length) return 0
  let lo = 0
  let hi = times.length - 1
  let answer = 0
  while (lo <= hi) {
    const mid = Math.floor((lo + hi) / 2)
    if (times[mid] <= time + 1e-4) {
      answer = mid
      lo = mid + 1
    } else {
      hi = mid - 1
    }
  }
  return answer
}

async function waitPumpIdle() {
  if (pumpPromise) {
    try {
      await pumpPromise
    } catch (error) {
      // pump errors are logged by startPump
    }
  }
}

function clearOverlay() {
  if (!overlayCanvas.value) return
  const ctx = overlayCanvas.value.getContext('2d')
  ctx.clearRect(0, 0, overlayCanvas.value.width, overlayCanvas.value.height)
}

function ensureOverlayCtx() {
  if (!overlayCanvas.value) return null
  if (!overlayCtx) overlayCtx = overlayCanvas.value.getContext('2d')
  return overlayCtx
}

function releaseBitmaps() {
  for (const bitmap of bitmaps.values()) {
    if (bitmap && bitmap.close) bitmap.close()
  }
  bitmaps.clear()
  bitmapOrder = []
}

function resetMaskCanvas() {
  if (!maskCanvas || !maskCtx) return
  maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height)
  maskHasContent.value = false
}

function setupCanvases() {
  const overlay = overlayCanvas.value
  if (!overlay) return
  const w = Math.max(1, targetWidth.value)
  const h = Math.max(1, targetHeight.value)
  overlay.width = w
  overlay.height = h
  overlayCtx = overlay.getContext('2d')

  maskCanvas = document.createElement('canvas')
  maskCanvas.width = w
  maskCanvas.height = h
  maskCtx = maskCanvas.getContext('2d')

  tintCanvas = document.createElement('canvas')
  tintCanvas.width = w
  tintCanvas.height = h
  tintCtx = tintCanvas.getContext('2d')

  decodeCanvas = document.createElement('canvas')
  decodeCanvas.width = w
  decodeCanvas.height = h
  decodeCtx = decodeCanvas.getContext('2d', { willReadFrequently: true })

  clearMaskCanvas()
  clearOverlay()
}

function drawTintedMask() {
  const ctx = ensureOverlayCtx()
  if (!ctx || !maskCanvas || !tintCanvas || !tintCtx) return
  const w = overlayCanvas.value.width
  const h = overlayCanvas.value.height
  tintCtx.clearRect(0, 0, w, h)
  tintCtx.globalCompositeOperation = 'source-over'
  tintCtx.drawImage(maskCanvas, 0, 0, w, h)
  tintCtx.globalCompositeOperation = 'source-in'
  tintCtx.fillStyle = 'rgb(77, 208, 225)'
  tintCtx.fillRect(0, 0, w, h)
  tintCtx.globalCompositeOperation = 'source-over'

  ctx.clearRect(0, 0, w, h)
  ctx.save()
  ctx.globalAlpha = 0.5
  ctx.drawImage(tintCanvas, 0, 0)
  ctx.restore()
}

function brushVisible() {
  return phase.value === 'editing' || (phase.value === 'ready' && promptMode.value === 'mask')
}

function drawBrushCursor(ctx) {
  if (!ctx || !brushHover || !brushVisible()) return
  const [x, y] = brushHover
  const radius = Math.max(2, brushSize.value / 2)
  const color = brushErase.value ? 'rgb(255, 92, 122)' : 'rgb(77, 208, 225)'
  const fill = brushErase.value ? 'rgba(255, 92, 122, 0.18)' : 'rgba(77, 208, 225, 0.18)'
  ctx.save()
  ctx.beginPath()
  ctx.arc(x, y, radius, 0, Math.PI * 2)
  ctx.fillStyle = fill
  ctx.fill()
  ctx.lineWidth = 4
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.55)'
  ctx.stroke()
  ctx.lineWidth = 2
  ctx.strokeStyle = color
  ctx.stroke()
  ctx.beginPath()
  ctx.arc(x, y, Math.max(1.5, Math.min(3, radius / 4)), 0, Math.PI * 2)
  ctx.fillStyle = color
  ctx.fill()
  ctx.restore()
}

function renderReadyOverlay() {
  const ctx = ensureOverlayCtx()
  if (!ctx) return
  clearOverlay()
  if (promptMode.value === 'mask') {
    if (maskHasContent.value) drawTintedMask()
    drawBrushCursor(ctx)
    return
  }
  if (promptMode.value === 'point' && promptPoint.value) {
    const [x, y] = promptPoint.value
    ctx.save()
    ctx.strokeStyle = 'rgb(77, 208, 225)'
    ctx.fillStyle = 'rgba(77, 208, 225, 0.25)'
    ctx.lineWidth = Math.max(2, overlayCanvas.value.width / 320)
    ctx.beginPath()
    ctx.arc(x, y, Math.max(10, overlayCanvas.value.width / 80), 0, Math.PI * 2)
    ctx.fill()
    ctx.stroke()
    ctx.beginPath()
    ctx.moveTo(x - 16, y)
    ctx.lineTo(x + 16, y)
    ctx.moveTo(x, y - 16)
    ctx.lineTo(x, y + 16)
    ctx.stroke()
    ctx.restore()
  }
  if (promptMode.value === 'box' && promptBox.value) {
    const [x0, y0, x1, y1] = promptBox.value
    ctx.save()
    ctx.strokeStyle = 'rgb(77, 208, 225)'
    ctx.fillStyle = 'rgba(77, 208, 225, 0.12)'
    ctx.lineWidth = Math.max(2, overlayCanvas.value.width / 320)
    ctx.setLineDash([8, 6])
    const x = Math.min(x0, x1)
    const y = Math.min(y0, y1)
    const w = Math.abs(x1 - x0)
    const h = Math.abs(y1 - y0)
    ctx.fillRect(x, y, w, h)
    ctx.strokeRect(x, y, w, h)
    ctx.restore()
  }
}

function renderMaskEditingOverlay() {
  clearOverlay()
  drawTintedMask()
  drawBrushCursor(ensureOverlayCtx())
}

function renderOverlay() {
  if (phase.value === 'ready') renderReadyOverlay()
  else if (phase.value === 'editing') renderMaskEditingOverlay()
}

async function blobToMaskCanvas(blob) {
  const token = ++maskLoadToken
  if (!maskCanvas || !maskCtx || !decodeCanvas || !decodeCtx) return false
  let bitmap = null
  try {
    bitmap = await createImageBitmap(blob)
    if (token !== maskLoadToken) return false
    const w = maskCanvas.width
    const h = maskCanvas.height
    decodeCtx.clearRect(0, 0, w, h)
    decodeCtx.drawImage(bitmap, 0, 0, w, h)
    const src = decodeCtx.getImageData(0, 0, w, h).data
    const out = maskCtx.createImageData(w, h)
    const dst = out.data
    let hasContent = false
    for (let p = 0; p < src.length; p += 4) {
      if (src[p] > 0) {
        dst[p] = 255
        dst[p + 1] = 255
        dst[p + 2] = 255
        dst[p + 3] = 255
        hasContent = true
      }
    }
    if (token !== maskLoadToken) return false
    maskCtx.clearRect(0, 0, w, h)
    maskCtx.putImageData(out, 0, 0)
    maskHasContent.value = hasContent
    return hasContent
  } catch (error) {
    log(`掩码加载失败：${error.message || error}`, 'error')
    return false
  } finally {
    if (bitmap && bitmap.close) bitmap.close()
  }
}

function importPredictedMask() {
  if (!firstPredictedBlob) return
  blobToMaskCanvas(firstPredictedBlob).then((ok) => {
    if (phase.value === 'editing') {
      renderMaskEditingOverlay()
      if (!ok) log('首帧预测掩码为空', 'warn')
    }
  })
}

function restorePredictedMask() {
  if (!firstPredictedBlob) return
  importPredictedMask()
}

function clearMaskCanvas() {
  resetMaskCanvas()
  renderOverlay()
}

function setPromptMode(mode) {
  if (promptLocked.value) return
  promptMode.value = mode
  pointerState = null
  brushHover = null
  renderReadyOverlay()
}

function eventToCanvas(event) {
  const canvas = overlayCanvas.value
  const rect = canvas.getBoundingClientRect()
  const x = ((event.clientX - rect.left) * canvas.width) / Math.max(1, rect.width)
  const y = ((event.clientY - rect.top) * canvas.height) / Math.max(1, rect.height)
  return [clamp(x, 0, canvas.width), clamp(y, 0, canvas.height)]
}

function paintMaskPoint(x, y) {
  if (!maskCtx) return
  maskCtx.save()
  maskCtx.globalCompositeOperation = brushErase.value ? 'destination-out' : 'source-over'
  maskCtx.fillStyle = 'rgba(255,255,255,1)'
  maskCtx.strokeStyle = 'rgba(255,255,255,1)'
  maskCtx.lineWidth = brushSize.value
  maskCtx.lineCap = 'round'
  maskCtx.lineJoin = 'round'
  if (pointerState && pointerState.last) {
    maskCtx.beginPath()
    maskCtx.moveTo(pointerState.last[0], pointerState.last[1])
    maskCtx.lineTo(x, y)
    maskCtx.stroke()
  }
  maskCtx.beginPath()
  maskCtx.arc(x, y, Math.max(1, brushSize.value / 2), 0, Math.PI * 2)
  maskCtx.fill()
  maskCtx.restore()
}

function onCanvasPointerDown(event) {
  if (!overlayInteractive.value) return
  const canvas = overlayCanvas.value
  try {
    canvas.setPointerCapture(event.pointerId)
  } catch (error) {
    // ignore
  }
  const [x, y] = eventToCanvas(event)
  brushHover = [x, y]
  if (phase.value === 'ready') {
    if (promptMode.value === 'point') {
      promptPoint.value = [Math.round(x), Math.round(y)]
      renderReadyOverlay()
      return
    }
    if (promptMode.value === 'box') {
      promptBox.value = [x, y, x, y]
      pointerState = { type: 'box', start: [x, y] }
      renderReadyOverlay()
      return
    }
    if (promptMode.value === 'mask') {
      pointerState = { type: 'brush', last: [x, y] }
      paintMaskPoint(x, y)
      maskHasContent.value = true
      renderMaskEditingOverlay()
    }
    return
  }
  if (phase.value === 'editing') {
    pointerState = { type: 'brush', last: [x, y] }
    paintMaskPoint(x, y)
    maskHasContent.value = true
    renderMaskEditingOverlay()
  }
}

function onCanvasPointerMove(event) {
  const [x, y] = eventToCanvas(event)
  if (brushVisible()) {
    brushHover = [x, y]
    if (!pointerState) {
      renderMaskEditingOverlay()
    }
  }
  if (!pointerState) return
  if (pointerState.type === 'box') {
    pointerState.end = [x, y]
    promptBox.value = [pointerState.start[0], pointerState.start[1], x, y]
    renderReadyOverlay()
    return
  }
  if (pointerState.type === 'brush') {
    paintMaskPoint(x, y)
    pointerState.last = [x, y]
    maskHasContent.value = true
    renderMaskEditingOverlay()
  }
}

function onCanvasPointerUp(event) {
  if (!pointerState) return
  try {
    overlayCanvas.value?.releasePointerCapture(event.pointerId)
  } catch (error) {
    // ignore
  }
  const [x, y] = eventToCanvas(event)
  if (brushVisible()) brushHover = [x, y]
  if (pointerState.type === 'box') {
    const box = promptBox.value
    if (box && (Math.abs(box[2] - box[0]) < 2 || Math.abs(box[3] - box[1]) < 2)) {
      promptBox.value = null
    }
    pointerState = null
    renderReadyOverlay()
    return
  }
  pointerState = null
  if (brushVisible()) renderMaskEditingOverlay()
}

function onCanvasPointerLeave() {
  if (pointerState) return
  if (!brushHover) return
  brushHover = null
  if (phase.value === 'editing') renderMaskEditingOverlay()
  else if (phase.value === 'ready') renderReadyOverlay()
}

function exportMaskBlob() {
  return new Promise((resolve, reject) => {
    const canvas = document.createElement('canvas')
    canvas.width = Math.max(1, targetWidth.value)
    canvas.height = Math.max(1, targetHeight.value)
    const ctx = canvas.getContext('2d')
    ctx.fillStyle = '#000000'
    ctx.fillRect(0, 0, canvas.width, canvas.height)
    if (maskCanvas) ctx.drawImage(maskCanvas, 0, 0, canvas.width, canvas.height)
    canvas.toBlob((blob) => {
      if (blob) resolve(blob)
      else reject(new Error('掩码导出失败'))
    }, 'image/png')
  })
}

function clearCacheEntry(index) {
  const bitmap = bitmaps.get(index)
  if (bitmap && bitmap.close) bitmap.close()
  bitmaps.delete(index)
  bitmapOrder = bitmapOrder.filter((item) => item !== index)
}

async function getFrameBitmap(index) {
  if (bitmaps.has(index)) {
    bitmapOrder = bitmapOrder.filter((item) => item !== index)
    bitmapOrder.push(index)
    return bitmaps.get(index)
  }
  const blob = masks.get(index)
  if (!blob) return null
  const bitmap = await createImageBitmap(blob)
  bitmaps.set(index, bitmap)
  bitmapOrder.push(index)
  while (bitmapOrder.length > 60) {
    const oldIndex = bitmapOrder.shift()
    const oldBitmap = bitmaps.get(oldIndex)
    if (oldBitmap && oldBitmap.close) oldBitmap.close()
    bitmaps.delete(oldIndex)
  }
  return bitmap
}

function putFrameOverlay(bitmap) {
  const ctx = ensureOverlayCtx()
  if (!ctx || !decodeCtx || !decodeCanvas) return
  const w = overlayCanvas.value.width
  const h = overlayCanvas.value.height
  decodeCtx.clearRect(0, 0, w, h)
  decodeCtx.drawImage(bitmap, 0, 0, w, h)
  const src = decodeCtx.getImageData(0, 0, w, h).data
  const out = ctx.createImageData(w, h)
  const dst = out.data
  for (let p = 0; p < src.length; p += 4) {
    const value = src[p]
    if (value > 0) {
      const id = value === 255 ? 1 : value
      const color = palette[(id - 1) % palette.length]
      dst[p] = color[0]
      dst[p + 1] = color[1]
      dst[p + 2] = color[2]
      dst[p + 3] = 138
    }
  }
  ctx.clearRect(0, 0, w, h)
  ctx.putImageData(out, 0, 0)
}

async function displayFrame(index, options = {}) {
  const { seek = true } = options
  if (!totalFrames.value) return
  const target = clamp(Math.round(index), 0, totalFrames.value - 1)
  currentIndex.value = target
  if (seek && visibleVideo.value && visibleVideo.value.readyState >= 1) {
    const frameTime = frameTimes.value[target] ?? 0
    const time = Math.min(
      Math.max(0, (visibleVideo.value.duration || duration.value) - 0.001),
      Math.max(0, frameTime),
    )
    if (Math.abs(visibleVideo.value.currentTime - time) > 0.004) {
      try {
        visibleVideo.value.currentTime = time
      } catch (error) {
        // ignore seek errors
      }
    }
  }
  if (phase.value === 'ready') {
    renderReadyOverlay()
    return
  }
  if (phase.value === 'editing') {
    renderMaskEditingOverlay()
    return
  }
  if (phase.value === 'warming' || phase.value === 'preparing') {
    clearOverlay()
    return
  }
  const token = ++drawToken
  if (masks.has(target)) {
    const bitmap = await getFrameBitmap(target)
    if (token !== drawToken) return
    if (bitmap) {
      putFrameOverlay(bitmap)
      return
    }
  }
  if (token === drawToken) clearOverlay()
}

function pausePlayback() {
  playing.value = false
  if (rafId) {
    cancelAnimationFrame(rafId)
    rafId = 0
  }
  if (visibleVideo.value) {
    try {
      visibleVideo.value.pause()
    } catch (error) {
      // ignore
    }
  }
}

function togglePlay() {
  if (phase.value !== 'done') return
  const video = visibleVideo.value
  if (!video) return
  if (playing.value) {
    pausePlayback()
    return
  }
  if (video.ended || video.currentTime >= Math.max(0, video.duration - 0.01)) {
    video.currentTime = 0
  }
  playing.value = true
  video.play().then(() => {
    const tick = () => {
      if (!playing.value || !visibleVideo.value || visibleVideo.value.ended) {
        playing.value = false
        return
      }
      const idx = clamp(indexForTime(visibleVideo.value.currentTime), 0, totalFrames.value - 1)
      if (idx !== currentIndex.value) {
        currentIndex.value = idx
        displayFrame(idx, { seek: false })
      }
      rafId = requestAnimationFrame(tick)
    }
    rafId = requestAnimationFrame(tick)
  }).catch((error) => {
    playing.value = false
    log(`播放失败：${error.message || error}`, 'error')
  })
}

function onVideoEnded() {
  pausePlayback()
}

function onSliderInput(event) {
  pausePlayback()
  const index = Number(event.target.value)
  displayFrame(index, { seek: true })
}

function onVisibleMetadata() {
  if (visibleVideo.value) {
    visibleVideo.value.pause()
    try {
      visibleVideo.value.currentTime = 0
    } catch (error) {
      // ignore
    }
  }
}

function closeWebSocket() {
  wsGeneration += 1
  wsConnected.value = false
  const socket = ws
  ws = null
  if (socket) {
    socket.onopen = null
    socket.onmessage = null
    socket.onerror = null
    socket.onclose = null
    try {
      socket.close()
    } catch (error) {
      // ignore
    }
  }
}

function connectWebSocket() {
  return new Promise((resolve, reject) => {
    const generation = ++wsGeneration
    if (ws) {
      ws.onclose = null
      try { ws.close() } catch (error) { /* ignore */ }
      ws = null
    }
    wsConnected.value = false
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const socket = new WebSocket(`${protocol}//${window.location.host}/ws`)
    socket.binaryType = 'arraybuffer'
    ws = socket
    let settled = false
    const finish = (error) => {
      if (settled) return
      settled = true
      if (error) reject(error)
      else resolve()
    }
    socket.onopen = () => {
      if (generation !== wsGeneration) return
      wsConnected.value = true
      log('WebSocket 已连接')
      finish()
    }
    socket.onmessage = (event) => {
      if (generation !== wsGeneration) return
      handleWsMessage(event).catch((error) => {
        log(`消息处理失败：${error.message || error}`, 'error')
      })
    }
    socket.onerror = () => {
      if (generation !== wsGeneration) return
      log('WebSocket 连接异常', 'error')
    }
    socket.onclose = (event) => {
      if (generation !== wsGeneration) return
      wsConnected.value = false
      log(`WebSocket 已断开${event.reason ? `（${event.reason}）` : ''}`, 'warn')
      finish(new Error('WebSocket 连接已关闭'))
    }
    setTimeout(() => {
      if (!settled && generation === wsGeneration) {
        finish(new Error('WebSocket 连接超时'))
      }
    }, 10000)
  })
}

function maybeFinishStream() {
  if (phase.value !== 'running' || endStreamSent) return
  if (!ws || ws.readyState !== WebSocket.OPEN) return
  const count = frameTimes.value.length
  if (!count || nextSendIndex < count) return
  for (let i = 0; i < count; i += 1) {
    if (!masks.has(i)) return
  }
  ws.send(JSON.stringify({ type: 'end_stream' }))
  endStreamSent = true
}

function startPump() {
  if (pumpRunning) return
  pumpRunning = true
  let current = null
  current = pumpFrames().catch((error) => {
    log(`发送帧失败：${error.message || error}`, 'error')
  }).finally(() => {
    if (pumpPromise === current) {
      pumpRunning = false
      pumpPromise = null
    }
  })
  pumpPromise = current
}

async function pumpFrames() {
  const token = sessionToken
  try {
    while (true) {
      if (token !== sessionToken) break
      if (!ws || ws.readyState !== WebSocket.OPEN) break
      if (!['editing', 'running'].includes(phase.value)) break
      const maxIndex = Math.min(totalFrames.value - 1, highestReturned + settings.lead)
      if (nextSendIndex > maxIndex) break
      const index = nextSendIndex
      const time = frameTimes.value[index]
      if (time === undefined) break
      const width = captureWidth.value
      const height = captureHeight.value
      const blob = await frameExtractor.capture(time, width, height)
      if (token !== sessionToken) break
      if (!ws || ws.readyState !== WebSocket.OPEN) break
      const payload = await blob.arrayBuffer()
      if (token !== sessionToken) break
      ws.send(encodePacket({ type: 'frame', index, width, height }, payload))
      nextSendIndex = Math.max(nextSendIndex, index + 1)
    }
  } finally {
    maybeFinishStream()
  }
}

async function handleFirstMask(header, payload) {
  const blob = new Blob([payload], { type: 'image/png' })
  firstPredictedBlob = blob
  masks.set(0, blob)
  clearCacheEntry(0)
  receivedCount.value = masks.size
  phase.value = 'editing'
  highestReturned = 0
  log('收到 SAM3 首帧预测掩码，可擦除或添加', 'ok')
  await blobToMaskCanvas(blob)
  if (phase.value === 'editing') {
    renderMaskEditingOverlay()
    displayFrame(0, { seek: false })
  }
  startPump()
}

function handleMaskPacket(header, payload) {
  const frame = Number(header.frame)
  if (!Number.isFinite(frame)) return
  const blob = new Blob([payload], { type: 'image/png' })
  masks.set(frame, blob)
  clearCacheEntry(frame)
  receivedCount.value = masks.size
  if (frame > highestReturned) highestReturned = frame
  if (frame === totalFrames.value - 1 || frame % 10 === 0) {
    log(`已收到第 ${frame} 帧掩码`, 'info')
  }
  if (phase.value === 'running') {
    displayFrame(frame, { seek: true })
  }
  startPump()
  maybeFinishStream()
}

function handleTextMessage(message) {
  if (!message || typeof message !== 'object') return
  if (message.type === 'session_ready') {
    log('后端会话已就绪', 'ok')
    return
  }
  if (message.type === 'status') {
    if (message.message) log(message.message)
    if (message.stage === 'warming_model') {
      warmingText.value = message.message || '正在预热模型…'
    } else if (message.stage === 'segmenting') {
      warmingText.value = '正在使用 SAM3 分割首帧…'
    }
    return
  }
  if (message.type === 'warmup_complete') {
    log(`模型预热完成：${message.label || message.model}`, 'ok')
    warmingText.value = '模型预热完成，正在使用 SAM3 分割首帧…'
    return
  }
  if (message.type === 'done') {
    log(`推理完成，共 ${message.total_frames ?? totalFrames.value} 帧`, 'ok')
    phase.value = 'done'
    if (totalFrames.value > 0) {
      displayFrame(currentIndex.value, { seek: false })
    }
    return
  }
  if (message.type === 'error') {
    log(`错误：${message.message}`, 'error')
    if (['preparing', 'warming', 'running'].includes(phase.value)) {
      phase.value = 'error'
    }
    return
  }
  if (message.type === 'pong') return
}

async function handleWsMessage(event) {
  if (typeof event.data === 'string') {
    try {
      handleTextMessage(JSON.parse(event.data))
    } catch (error) {
      log(`无法解析服务端消息：${error.message || error}`, 'warn')
    }
    return
  }
  const { header, payload } = decodePacket(event.data)
  if (header.type === 'first_mask') {
    await handleFirstMask(header, payload)
  } else if (header.type === 'mask') {
    handleMaskPacket(header, payload)
  }
}

function resetPromptState(clearText = false) {
  promptPoint.value = null
  promptBox.value = null
  pointerState = null
  brushErase.value = false
  if (clearText) textPrompt.value = ''
  resetMaskCanvas()
}

function resetMediaState() {
  pausePlayback()
  releaseBitmaps()
  masks = new Map()
  receivedCount.value = 0
  currentIndex.value = 0
  highestReturned = 0
  nextSendIndex = 1
  firstPredictedBlob = null
  confirmedMaskBlob = null
  hasConfirmedMask.value = false
  runBaseModel.value = ''
  runScheme.value = ''
  brushHover = null
  frameTimes.value = []
  totalFrames.value = 0
  endStreamSent = false
  pumpRunning = false
  pumpPromise = null
  drawToken += 1
  maskLoadToken += 1
  clearOverlay()
}

async function prepareVideo(file) {
  if (!file) return
  const token = ++sessionToken
  pausePlayback()
  closeWebSocket()
  resetMediaState()
  resetPromptState(true)
  logs.value = []
  phase.value = 'preparing'
  warmingText.value = '正在预热模型并分割首帧…'

  if (frameExtractor) {
    frameExtractor.dispose()
    frameExtractor = null
  }
  if (videoUrl.value) {
    URL.revokeObjectURL(videoUrl.value)
    videoUrl.value = ''
  }
  videoFile.value = file
  await nextTick()
  if (token !== sessionToken) return

  const url = URL.createObjectURL(file)
  videoUrl.value = url
  frameExtractor = new FrameExtractor()
  log(`正在读取视频：${file.name}`)
  try {
    await frameExtractor.load(url)
    if (token !== sessionToken) return
    const probe = frameExtractor.video
    const w = probe.videoWidth
    const h = probe.videoHeight
    const dur = probe.duration
    if (!w || !h || !Number.isFinite(dur) || dur <= 0) {
      throw new Error('无法读取视频尺寸或时长')
    }
    originalWidth.value = w
    originalHeight.value = h
    duration.value = dur
    computeCaptureSize()
  targetWidth.value = captureWidth.value
  targetHeight.value = captureHeight.value
  brushHover = null
  frameTimes.value = buildInitialSchedule(dur, settings.fps)
    totalFrames.value = frameTimes.value.length
    await nextTick()
    if (token !== sessionToken) return

    if (visibleVideo.value) {
      visibleVideo.value.pause()
      if (visibleVideo.value.readyState < 1) {
        await waitForEvent(visibleVideo.value, 'loadedmetadata', 8000).catch(() => {})
      }
      try {
        visibleVideo.value.currentTime = 0
      } catch (error) {
        // ignore
      }
    }
    setupCanvases()
    const firstBlob = await frameExtractor.capture(0, captureWidth.value, captureHeight.value)
    if (token !== sessionToken) return
    await connectWebSocket()
    if (token !== sessionToken) {
      closeWebSocket()
      return
    }
    const firstPayload = await firstBlob.arrayBuffer()
    ws.send(encodePacket({
      type: 'first_frame',
      width: targetWidth.value,
      height: targetHeight.value,
      total_frames: totalFrames.value,
      fps: settings.fps,
    }, firstPayload))
    phase.value = 'ready'
    renderReadyOverlay()
    log(`首帧已发送（${targetWidth.value}×${targetHeight.value}，共 ${totalFrames.value} 帧 @ ${settings.fps}fps）`, 'ok')
  } catch (error) {
    if (token !== sessionToken) return
    closeWebSocket()
    phase.value = 'error'
    log(`准备视频失败：${error.message || error}`, 'error')
  }
}

async function resetSessionAndReconnect() {
  if (!videoFile.value) return
  await prepareVideo(videoFile.value)
}

async function startSession() {
  if (!canStart.value) return
  const token = sessionToken
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    log('WebSocket 未连接', 'error')
    return
  }
  try {
    const prompt = { mode: promptMode.value }
    if (promptMode.value === 'point') {
      prompt.point = [Number(promptPoint.value[0].toFixed(1)), Number(promptPoint.value[1].toFixed(1))]
    } else if (promptMode.value === 'box') {
      const box = promptBox.value
      const x0 = Math.min(box[0], box[2])
      const x1 = Math.max(box[0], box[2])
      const y0 = Math.min(box[1], box[3])
      const y1 = Math.max(box[1], box[3])
      prompt.box = [x0, y0, x1, y1].map((v) => Number(v.toFixed(1)))
    } else if (promptMode.value === 'text') {
      prompt.text = textPrompt.value.trim()
    } else if (promptMode.value === 'mask') {
      const blob = await exportMaskBlob()
      if (token !== sessionToken) return
      prompt.mask_png_base64 = await blobToBase64(blob)
    }
    if (token !== sessionToken) return
    runBaseModel.value = baseModel.value
    runScheme.value = scheme.value
    phase.value = 'warming'
    warmingText.value = '正在预热模型…'
    clearOverlay()
    ws.send(JSON.stringify({
      type: 'start',
      base_model: baseModel.value,
      scheme: scheme.value,
      prompt,
    }))
    log(`已发送开始请求：${baseModelName(baseModel.value)} · ${schemeName(scheme.value)} · ${phaseName(promptMode.value)}`)
  } catch (error) {
    log(`发送开始请求失败：${error.message || error}`, 'error')
  }
}

async function confirmMask() {
  if (phase.value !== 'editing' || !maskHasContent.value) return
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    log('WebSocket 未连接', 'error')
    return
  }
  const token = sessionToken
  try {
    const blob = await exportMaskBlob()
    if (token !== sessionToken) return
    const payload = await blob.arrayBuffer()
    confirmedMaskBlob = blob
    hasConfirmedMask.value = true
    masks.set(0, blob)
    clearCacheEntry(0)
    receivedCount.value = masks.size
    ws.send(encodePacket({
      type: 'confirm_mask',
      width: targetWidth.value,
      height: targetHeight.value,
    }, payload))
    phase.value = 'running'
    log('已确认首帧掩码，等待后端逐帧返回结果…', 'ok')
    displayFrame(0, { seek: false })
    maybeFinishStream()
  } catch (error) {
    log(`确认掩码失败：${error.message || error}`, 'error')
  }
}

async function rerunWithMask() {
  if (!canRerun.value || !confirmedMaskBlob || !videoFile.value) return
  const maskBlob = confirmedMaskBlob
  const newBase = baseModel.value
  const newScheme = scheme.value
  const token = ++sessionToken
  pausePlayback()
  closeWebSocket()
  resetMediaState()
  runBaseModel.value = newBase
  runScheme.value = newScheme
  confirmedMaskBlob = maskBlob
  hasConfirmedMask.value = true
  frameTimes.value = buildInitialSchedule(duration.value, settings.fps)
  totalFrames.value = frameTimes.value.length
  currentIndex.value = 0
  highestReturned = 0
  nextSendIndex = 1
  masks = new Map()
  masks.set(0, maskBlob)
  receivedCount.value = 1
  resetMaskCanvas()
  clearOverlay()
  phase.value = 'warming'
  log(`使用相同首帧掩码重新推理：${baseModelName(newBase)} · ${schemeName(newScheme)}`, 'ok')
  try {
    if (!frameExtractor) throw new Error('视频帧提取器未就绪')
    const firstBlob = await frameExtractor.capture(0, targetWidth.value, targetHeight.value)
    if (token !== sessionToken) return
    await connectWebSocket()
    if (token !== sessionToken) {
      closeWebSocket()
      return
    }
    const firstPayload = await firstBlob.arrayBuffer()
    if (token !== sessionToken) return
    ws.send(encodePacket({
      type: 'first_frame',
      width: targetWidth.value,
      height: targetHeight.value,
      total_frames: totalFrames.value,
      fps: settings.fps,
    }, firstPayload))
    const maskPayload = await maskBlob.arrayBuffer()
    if (token !== sessionToken) return
    ws.send(encodePacket({
      type: 'start_with_mask',
      base_model: newBase,
      scheme: newScheme,
      width: targetWidth.value,
      height: targetHeight.value,
    }, maskPayload))
    phase.value = 'running'
    displayFrame(0, { seek: true })
    startPump()
    maybeFinishStream()
  } catch (error) {
    if (token !== sessionToken) return
    closeWebSocket()
    phase.value = 'error'
    log(`重新推理失败：${error.message || error}`, 'error')
  }
}

function videoBaseName() {
  return sanitizeBaseName(videoFile.value?.name || 'video')
}

async function downloadMasks() {
  if (exportingMasks.value || phase.value !== 'done' || !videoFile.value) return
  exportingMasks.value = true
  masksExportProgress.value = 0
  log('开始导出掩码压缩包…')
  try {
    const zipBlob = await buildMasksZip({
      masks,
      totalFrames: totalFrames.value,
      videoName: videoFile.value.name,
      originalWidth: originalWidth.value,
      originalHeight: originalHeight.value,
      onProgress: (done, total) => {
        masksExportProgress.value = total ? Math.round((done / total) * 100) : 0
      },
    })
    triggerDownload(zipBlob, `${videoBaseName()}_masks.zip`)
    log('掩码压缩包已下载', 'ok')
  } catch (error) {
    log(`导出掩码失败：${error.message || error}`, 'error')
  } finally {
    exportingMasks.value = false
  }
}

async function startMaskedVideoDownload(options) {
  showVideoDownload.value = false
  if (exportingVideo.value || phase.value !== 'done' || !videoFile.value) return
  const fps = Math.max(1, Math.min(60, Number(options?.fps) || settings.fps || 6))
  const resolution = Number(options?.resolution) || settings.resolution || 480
  exportingVideo.value = true
  exportProgress.value = 0
  log(`开始导出带掩码视频：${fps} fps · ${resolution}P`)
  let exportVideo = null
  let recorder = null
  let stream = null
  let drawActive = false
  let recordingStartedAt = 0
  try {
    const { width, height } = computeEvenExportSize(originalWidth.value, originalHeight.value, resolution)
    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d')
    exportVideo = document.createElement('video')
    exportVideo.muted = true
    exportVideo.playsInline = true
    exportVideo.preload = 'auto'
    exportVideo.className = 'hidden-video'
    exportVideo.src = videoUrl.value
    document.body.appendChild(exportVideo)
    if (exportVideo.readyState < 1) {
      await waitForEvent(exportVideo, 'loadedmetadata', 8000)
    }
    if (exportVideo.readyState < 2) {
      await waitForEvent(exportVideo, 'loadeddata', 8000).catch(() => {})
    }
    const mime = pickRecordingMime()
    if (!mime) throw new Error('当前浏览器不支持视频录制')

    let lastMaskIdx = 0
    let readyIdx = -1
    let currentMaskCanvas = null
    const ensureMask = async (index) => {
      if (index === lastMaskIdx && readyIdx === index) return
      lastMaskIdx = index
      try {
        const bitmap = await getFrameBitmap(index)
        if (lastMaskIdx !== index) return
        currentMaskCanvas = bitmap ? colorizeMaskBitmap(bitmap) : null
        readyIdx = index
      } catch (error) {
        if (lastMaskIdx === index) {
          currentMaskCanvas = null
          readyIdx = index
        }
      }
    }
    await ensureMask(0)

    const canvasStream = canvas.captureStream(fps)
    stream = new MediaStream()
    for (const track of canvasStream.getVideoTracks()) stream.addTrack(track)
    const bitrate = Math.min(12_000_000, Math.max(1_500_000, Math.round(width * height * fps * 0.12)))
    recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: bitrate })
    const chunks = []
    recorder.ondataavailable = (event) => {
      if (event.data && event.data.size) chunks.push(event.data)
    }
    const stopped = new Promise((resolve, reject) => {
      recorder.onstop = () => resolve()
      recorder.onerror = (event) => reject(event.error || new Error('视频录制失败'))
    })

    const paintFrame = (time) => {
      ctx.clearRect(0, 0, width, height)
      ctx.drawImage(exportVideo, 0, 0, width, height)
      const idx = clamp(indexForTime(time), 0, Math.max(0, totalFrames.value - 1))
      if (idx !== lastMaskIdx) ensureMask(idx)
      if (currentMaskCanvas && readyIdx === idx) {
        ctx.save()
        ctx.imageSmoothingEnabled = false
        ctx.drawImage(currentMaskCanvas, 0, 0, width, height)
        ctx.restore()
      }
    }

    const drawFrame = () => {
      if (!drawActive) return
      const time = exportVideo.currentTime
      paintFrame(time)
      const totalDuration = Number.isFinite(exportVideo.duration) && exportVideo.duration > 0
        ? exportVideo.duration
        : duration.value
      exportProgress.value = Math.min(99, Math.round((time / Math.max(0.001, totalDuration)) * 100))
      exportRafId = requestAnimationFrame(drawFrame)
    }

    paintFrame(0)
    const ended = new Promise((resolve, reject) => {
      exportVideo.addEventListener('ended', () => resolve(), { once: true })
      exportVideo.addEventListener('error', () => reject(new Error('视频解码失败')), { once: true })
    })
    recorder.start(1000)
    recordingStartedAt = performance.now()
    drawActive = true
    try {
      await exportVideo.play()
    } catch (error) {
      exportVideo.muted = true
      await exportVideo.play()
    }
    exportRafId = requestAnimationFrame(drawFrame)
    await ended
    await new Promise((resolve) => setTimeout(resolve, Math.max(120, Math.ceil(1000 / fps))))
    drawActive = false
    if (exportRafId) {
      cancelAnimationFrame(exportRafId)
      exportRafId = 0
    }
    if (recorder.state !== 'inactive') recorder.stop()
    const recordingMs = Math.max(1, Math.round(performance.now() - recordingStartedAt))
    await stopped
    const rawBlob = new Blob(chunks, { type: mime })
    const isMp4 = mime.includes('mp4')
    const blob = isMp4 ? rawBlob : await fixWebmDuration(rawBlob, recordingMs)
    const ext = isMp4 ? 'mp4' : 'webm'
    triggerDownload(blob, `${videoBaseName()}_masked_${fps}fps_${resolution}P.${ext}`)
    exportProgress.value = 100
    log('带掩码视频已下载', 'ok')
  } catch (error) {
    drawActive = false
    if (exportRafId) {
      cancelAnimationFrame(exportRafId)
      exportRafId = 0
    }
    if (recorder && recorder.state !== 'inactive') {
      try { recorder.stop() } catch (stopError) { /* ignore */ }
    }
    if (stream) {
      for (const track of stream.getTracks()) track.stop()
    }
    log(`导出视频失败：${error.message || error}`, 'error')
  } finally {
    exportingVideo.value = false
    if (exportVideo) {
      try {
        exportVideo.pause()
        exportVideo.removeAttribute('src')
        exportVideo.load()
        exportVideo.remove()
      } catch (error) {
        // ignore
      }
    }
  }
}

async function resendFirstFrameForResolution() {
  const token = sessionToken
  if (!frameExtractor || !ws || ws.readyState !== WebSocket.OPEN) return
  const oldW = targetWidth.value
  const oldH = targetHeight.value
  const newW = captureWidth.value
  const newH = captureHeight.value
  if (newW === oldW && newH === oldH) return
  releaseBitmaps()
  masks = new Map()
  receivedCount.value = 0
  currentIndex.value = 0
  highestReturned = 0
  nextSendIndex = 1
  endStreamSent = false
  firstPredictedBlob = null
  clearOverlay()
  if (promptPoint.value && oldW && oldH) {
    promptPoint.value = [
      Math.round(promptPoint.value[0] * (newW / oldW)),
      Math.round(promptPoint.value[1] * (newH / oldH)),
    ]
  }
  if (promptBox.value && oldW && oldH) {
    const [x0, y0, x1, y1] = promptBox.value
    promptBox.value = [
      x0 * (newW / oldW),
      y0 * (newH / oldH),
      x1 * (newW / oldW),
      y1 * (newH / oldH),
    ]
  }
  targetWidth.value = newW
  targetHeight.value = newH
  brushHover = null
  setupCanvases()
  clearMaskCanvas()
  const firstBlob = await frameExtractor.capture(0, newW, newH)
  if (token !== sessionToken) return
  const firstPayload = await firstBlob.arrayBuffer()
  if (token !== sessionToken) return
  ws.send(encodePacket({
    type: 'first_frame',
    width: newW,
    height: newH,
    total_frames: totalFrames.value,
    fps: settings.fps,
  }, firstPayload))
  renderReadyOverlay()
  log(`首帧分辨率已更新为 ${newW}×${newH}，已重新发送首帧`)
}

async function applySettings(nextSettings) {
  const active = ['ready', 'warming', 'editing', 'running'].includes(phase.value)
  if (videoFile.value && active) {
    await waitPumpIdle()
  }
  const old = { fps: settings.fps, resolution: settings.resolution, lead: settings.lead }
  const fpsChanged = nextSettings.fps !== old.fps
  const resolutionChanged = nextSettings.resolution !== old.resolution
  const leadChanged = nextSettings.lead !== old.lead
  settings.fps = nextSettings.fps
  settings.resolution = nextSettings.resolution
  settings.lead = nextSettings.lead
  showSettings.value = false
  log(`设置已更新：${settings.fps} fps · ${settings.resolution}P · 领先 ${settings.lead} 帧`)
  if (!videoFile.value) return
  if (phase.value === 'done') {
    log('当前会话已完成的帧保持不变，不会重新推理', 'info')
    return
  }
  if (!active) return
  computeCaptureSize()
  if (fpsChanged) {
    updateScheduleForFps()
    log(`帧率已切换为 ${settings.fps} fps，已发送/推理过的帧保持不变`, 'info')
  }
  if (resolutionChanged && phase.value === 'ready') {
    await resendFirstFrameForResolution()
  }
  if (phase.value === 'editing' || phase.value === 'running') {
    if (endStreamSent && nextSendIndex < frameTimes.value.length) {
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'reopen_stream' }))
      }
      endStreamSent = false
    }
    if (leadChanged || fpsChanged || resolutionChanged) {
      startPump()
      maybeFinishStream()
    }
  } else if (phase.value === 'ready') {
    renderReadyOverlay()
  }
}

function chooseFile() {
  if (fileInput.value) {
    fileInput.value.value = ''
    fileInput.value.click()
  }
}

function acceptFile(file) {
  if (!file) return
  const isVideo = file.type && file.type.startsWith('video/')
  const byName = /\.(mp4|m4v|webm|mov|mkv|avi|ogv)$/i.test(file.name || '')
  if (!isVideo && !byName) {
    log('请选择视频文件', 'error')
    return
  }
  prepareVideo(file)
}

function onFileInput(event) {
  const file = event.target.files?.[0]
  if (file) acceptFile(file)
}

function onWindowDragOver(event) {
  event.preventDefault()
  if (event.dataTransfer && Array.from(event.dataTransfer.types || []).includes('Files')) {
    dragActive.value = true
  }
}

function onWindowDragLeave(event) {
  if (!event.relatedTarget) dragActive.value = false
}

function onWindowDrop(event) {
  event.preventDefault()
  dragActive.value = false
  const file = event.dataTransfer?.files?.[0]
  if (file) acceptFile(file)
}

watch([brushSize, brushErase], () => {
  if (brushVisible()) renderOverlay()
})

onMounted(() => {
  window.addEventListener('dragover', onWindowDragOver)
  window.addEventListener('dragleave', onWindowDragLeave)
  window.addEventListener('drop', onWindowDrop)
})

onBeforeUnmount(() => {
  sessionToken += 1
  pausePlayback()
  closeWebSocket()
  releaseBitmaps()
  if (frameExtractor) frameExtractor.dispose()
  window.removeEventListener('dragover', onWindowDragOver)
  window.removeEventListener('dragleave', onWindowDragLeave)
  window.removeEventListener('drop', onWindowDrop)
  if (videoUrl.value) URL.revokeObjectURL(videoUrl.value)
})
</script>
