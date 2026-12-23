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
            <div class="stage-frame" :style="{ '--frame-ratio': frameRatio }">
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
import SettingsModal from './components/SettingsModal.vue'
import VideoDownloadModal from './components/VideoDownloadModal.vue'
import { baseModels, promptModes, schemes } from './constants.js'
import { useApplicationState } from './composables/useApplicationState.js'
import { useCanvasLayers } from './composables/useCanvasLayers.js'
import { useDerivedState } from './composables/useDerivedState.js'
import { useFramePlayback } from './composables/useFramePlayback.js'
import { useInferenceActions } from './composables/useInferenceActions.js'
import { useLifecycle } from './composables/useLifecycle.js'
import { useMaskEditing } from './composables/useMaskEditing.js'
import { useMediaPreparation } from './composables/useMediaPreparation.js'
import { useServerMessages } from './composables/useServerMessages.js'
import { useSettingsApplication } from './composables/useSettingsApplication.js'
import { useVideoExport } from './composables/useVideoExport.js'
import { useWebSocketConnection } from './composables/useWebSocketConnection.js'

const application = useApplicationState()
useDerivedState(application)
useCanvasLayers(application)
useMaskEditing(application)
useFramePlayback(application)
useWebSocketConnection(application)
useServerMessages(application)
useMediaPreparation(application)
useInferenceActions(application)
useVideoExport(application)
useSettingsApplication(application)
useLifecycle(application)

const {
  settings,
  showSettings,
  baseModel,
  scheme,
  promptMode,
  textPrompt,
  promptPoint,
  promptBox,
  brushErase,
  brushSize,
  maskHasContent,
  phase,
  warmingText,
  logs,
  wsConnected,
  dragActive,
  fileInput,
  visibleVideo,
  extractVideo,
  overlayCanvas,
  videoFile,
  videoUrl,
  originalWidth,
  originalHeight,
  captureWidth,
  captureHeight,
  totalFrames,
  currentIndex,
  receivedCount,
  playing,
  showVideoDownload,
  exportingMasks,
  exportingVideo,
  masksExportProgress,
  exportProgress,
  frameRatio,
  maskEditing,
  overlayInteractive,
  phaseLabel,
  progressPercent,
  canRerun,
  timelineLabel,
  canStart,
  stageHint,
  chooseFile,
  resetSessionAndReconnect,
  togglePlay,
  onSliderInput,
  onVisibleMetadata,
  onVideoEnded,
  onCanvasPointerDown,
  onCanvasPointerMove,
  onCanvasPointerUp,
  onCanvasPointerLeave,
  setPromptMode,
  restorePredictedMask,
  clearMaskCanvas,
  startSession,
  confirmMask,
  rerunWithMask,
  downloadMasks,
  startMaskedVideoDownload,
  applySettings,
  onFileInput,
} = application
</script>
