/**
 * Computed values, labels, logging and schedule helpers for the application.
 */
import { computed } from 'vue'
import { baseModels, phaseLabels, promptModes, schemes } from '../constants.js'
import {
  buildFrameSchedule,
  clampValue,
  findIndexForTime,
  formatTime,
} from '../lib/timeUtils.js'

/**
 * Attach derived computed values and shared helper methods.
 * @param {Record<string, any>} application Shared application object.
 * @returns {void}
 */
export function useDerivedState(application) {
  const {
    settings,
    baseModel,
    runBaseModel,
    scheme,
    runScheme,
    promptMode,
    promptPoint,
    promptBox,
    maskHasContent,
    textPrompt,
    phase,
    wsConnected,
    videoFile,
    hasConfirmedMask,
    originalWidth,
    originalHeight,
    captureWidth,
    captureHeight,
    frameTimes,
    totalFrames,
    duration,
    currentIndex,
    receivedCount,
    logs,
    runtime,
  } = application

  application.frameRatio = computed(() => {
    if (!originalWidth.value || !originalHeight.value) {
      return 16 / 9
    }
    return originalWidth.value / originalHeight.value
  })

  application.controlsLocked = computed(
    () => !['empty', 'ready'].includes(phase.value),
  )
  application.promptLocked = computed(
    () => !['empty', 'ready'].includes(phase.value),
  )
  application.maskEditing = computed(() => phase.value === 'editing')
  application.overlayInteractive = computed(
    () => ['ready', 'editing'].includes(phase.value),
  )
  application.phaseLabel = computed(
    () => phaseLabels[phase.value] || phase.value,
  )
  application.progressPercent = computed(() => {
    if (!totalFrames.value) return 0
    return Math.min(
      100,
      Math.round((receivedCount.value / totalFrames.value) * 100),
    )
  })
  application.canRerun = computed(() => {
    if (
      !videoFile.value ||
      !hasConfirmedMask.value ||
      !runBaseModel.value
    ) {
      return false
    }
    return (
      baseModel.value !== runBaseModel.value ||
      scheme.value !== runScheme.value
    )
  })
  application.timelineLabel = computed(() => {
    const times = frameTimes.value
    const maxIndex = Math.max(0, times.length - 1)
    const frameIndex = clampValue(currentIndex.value, 0, maxIndex)
    const currentTime = times[frameIndex] ?? 0
    const totalTime =
      duration.value || times[times.length - 1] || 0
    return `${frameIndex} / ${maxIndex} · ${formatTime(currentTime)} / ${formatTime(totalTime)}`
  })
  application.canStart = computed(() => {
    if (phase.value !== 'ready' || !wsConnected.value) return false
    if (promptMode.value === 'point') return Boolean(promptPoint.value)
    if (promptMode.value === 'box') {
      if (!promptBox.value) return false
      const [xStart, yStart, xEnd, yEnd] = promptBox.value
      return (
        Math.abs(xEnd - xStart) >= 2 &&
        Math.abs(yEnd - yStart) >= 2
      )
    }
    if (promptMode.value === 'mask') return maskHasContent.value
    return textPrompt.value.trim().length > 0
  })
  application.stageHint = computed(() => {
    if (phase.value === 'preparing') return '正在读取视频并发送首帧…'
    if (phase.value === 'ready') {
      return '在画面上给出首帧提示，然后点击“开始”。'
    }
    if (phase.value === 'warming') {
      return '后端正在预热模型，并用 SAM3 分割首帧。'
    }
    if (phase.value === 'editing') {
      return '可擦除或添加掩码；确认后开始逐帧推理。'
    }
    if (phase.value === 'running') {
      return '后端每推理完一帧就回传一帧，前端同步推送后续帧。'
    }
    if (phase.value === 'done') {
      return '推理完成，可拖动进度条或点击播放回放。'
    }
    if (phase.value === 'error') return '发生错误，可重新准备当前视频。'
    return ''
  })

  application.log = function log(text, kind = 'info') {
    const currentTime = new Date()
    const time = currentTime.toLocaleTimeString('zh-CN', {
      hour12: false,
    })
    logs.value.push({ time, text, kind })
    if (logs.value.length > 150) logs.value.shift()
  }

  application.phaseName = function phaseName(mode) {
    return (
      promptModes.find((item) => item.value === mode)?.label || mode
    )
  }
  application.baseModelName = function baseModelName(key) {
    return (
      baseModels.find((item) => item.value === key)?.label || key
    )
  }
  application.schemeName = function schemeName(key) {
    return schemes.find((item) => item.value === key)?.label || key
  }

  application.computeCaptureSize = function computeCaptureSize() {
    if (!originalWidth.value || !originalHeight.value) {
      captureWidth.value = 0
      captureHeight.value = 0
      return
    }
    const shortSide = Math.min(
      originalWidth.value,
      originalHeight.value,
    )
    const scale = Math.min(
      1,
      settings.resolution / shortSide,
    )
    captureWidth.value = Math.max(
      2,
      Math.round(originalWidth.value * scale),
    )
    captureHeight.value = Math.max(
      2,
      Math.round(originalHeight.value * scale),
    )
  }

  application.updateScheduleForFps = function updateScheduleForFps() {
    const currentTimes = frameTimes.value
    const sentCount = clampValue(
      runtime.nextSendIndex,
      1,
      Math.max(1, currentTimes.length),
    )
    const prefix = currentTimes.slice(0, sentCount)
    if (!prefix.length) prefix.push(0)
    const lastTime = prefix[prefix.length - 1] ?? 0
    const step = 1 / Math.max(1, settings.fps)
    let nextTime = lastTime + step
    while (nextTime < duration.value - 1e-6) {
      prefix.push(Number(nextTime.toFixed(6)))
      nextTime += step
    }
    frameTimes.value = prefix
    totalFrames.value = prefix.length
    if (currentIndex.value > totalFrames.value - 1) {
      currentIndex.value = totalFrames.value - 1
    }
  }

  application.indexForTime = function indexForTime(time) {
    return findIndexForTime(frameTimes.value, time)
  }

  application.buildInitialSchedule = buildFrameSchedule

  application.waitPumpIdle = async function waitPumpIdle() {
    if (!runtime.pumpPromise) return
    try {
      await runtime.pumpPromise
    } catch (error) {
      // Pump errors are already logged by the pump starter.
    }
  }
}
