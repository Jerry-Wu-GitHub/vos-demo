/**
 * Shared reactive state and mutable runtime holders for the VOS demo page.
 */
import { reactive, ref } from 'vue'
import { defaultSettings } from '../constants.js'

/**
 * Create all reactive bindings and non-reactive runtime holders.
 * @returns {Record<string, any>} Application state object.
 */
export function useApplicationState() {
  const settings = reactive({ ...defaultSettings })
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

  const runtime = {
    confirmedMaskBlob: null,
    socket: null,
    socketGeneration: 0,
    sessionToken: 0,
    frameExtractor: null,
    maskCanvas: null,
    maskContext: null,
    tintCanvas: null,
    tintContext: null,
    decodeCanvas: null,
    decodeContext: null,
    overlayContext: null,
    masks: new Map(),
    bitmaps: new Map(),
    bitmapOrder: [],
    nextSendIndex: 1,
    highestReturned: 0,
    pumpRunning: false,
    pumpPromise: null,
    endStreamSent: false,
    firstPredictedBlob: null,
    pointerState: null,
    brushHover: null,
    drawToken: 0,
    maskLoadToken: 0,
    animationFrameId: 0,
    exportAnimationFrameId: 0,
  }

  return {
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
    targetWidth,
    targetHeight,
    captureWidth,
    captureHeight,
    frameTimes,
    totalFrames,
    duration,
    currentIndex,
    receivedCount,
    playing,
    runBaseModel,
    runScheme,
    hasConfirmedMask,
    showVideoDownload,
    exportingMasks,
    exportingVideo,
    masksExportProgress,
    exportProgress,
    runtime,
  }
}
