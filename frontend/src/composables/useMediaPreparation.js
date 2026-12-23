/**
 * Video file preparation, frame extraction setup and first-frame upload.
 */
import { nextTick } from 'vue'
import { encodePacket } from '../lib/protocol.js'
import { FrameExtractor, waitForEvent } from '../lib/videoFrames.js'

/**
 * Attach media preparation and file drag/drop methods.
 * @param {Record<string, any>} application Shared application object.
 * @returns {void}
 */
export function useMediaPreparation(application) {
  const {
    settings,
    phase,
    warmingText,
    logs,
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
    runBaseModel,
    runScheme,
    hasConfirmedMask,
    dragActive,
    promptPoint,
    promptBox,
    brushErase,
    textPrompt,
    fileInput,
    visibleVideo,
    runtime,
  } = application

  application.resetPromptState = function resetPromptState(
    clearText = false,
  ) {
    promptPoint.value = null
    promptBox.value = null
    runtime.pointerState = null
    brushErase.value = false
    if (clearText) textPrompt.value = ''
    application.resetMaskCanvas()
  }

  application.resetMediaState = function resetMediaState() {
    application.pausePlayback()
    application.releaseBitmaps()
    runtime.masks = new Map()
    receivedCount.value = 0
    currentIndex.value = 0
    runtime.highestReturned = 0
    runtime.nextSendIndex = 1
    runtime.firstPredictedBlob = null
    runtime.confirmedMaskBlob = null
    hasConfirmedMask.value = false
    runBaseModel.value = ''
    runScheme.value = ''
    runtime.brushHover = null
    frameTimes.value = []
    totalFrames.value = 0
    runtime.endStreamSent = false
    runtime.pumpRunning = false
    runtime.pumpPromise = null
    runtime.drawToken += 1
    runtime.maskLoadToken += 1
    application.clearOverlay()
  }

  application.prepareVideo = async function prepareVideo(file) {
    if (!file) return
    const token = ++runtime.sessionToken
    application.pausePlayback()
    application.closeWebSocket()
    application.resetMediaState()
    application.resetPromptState(true)
    logs.value = []
    phase.value = 'preparing'
    warmingText.value = '正在预热模型并分割首帧…'

    if (runtime.frameExtractor) {
      runtime.frameExtractor.dispose()
      runtime.frameExtractor = null
    }
    if (videoUrl.value) {
      URL.revokeObjectURL(videoUrl.value)
      videoUrl.value = ''
    }
    videoFile.value = file
    await nextTick()
    if (token !== runtime.sessionToken) return

    const url = URL.createObjectURL(file)
    videoUrl.value = url
    runtime.frameExtractor = new FrameExtractor()
    application.log(`正在读取视频：${file.name}`)
    try {
      await runtime.frameExtractor.load(url)
      if (token !== runtime.sessionToken) return
      const probeVideo = runtime.frameExtractor.video
      const width = probeVideo.videoWidth
      const height = probeVideo.videoHeight
      const videoDuration = probeVideo.duration
      if (
        !width ||
        !height ||
        !Number.isFinite(videoDuration) ||
        videoDuration <= 0
      ) {
        throw new Error('无法读取视频尺寸或时长')
      }
      originalWidth.value = width
      originalHeight.value = height
      duration.value = videoDuration
      application.computeCaptureSize()
      targetWidth.value = captureWidth.value
      targetHeight.value = captureHeight.value
      runtime.brushHover = null
      frameTimes.value = application.buildInitialSchedule(
        videoDuration,
        settings.fps,
      )
      totalFrames.value = frameTimes.value.length
      await nextTick()
      if (token !== runtime.sessionToken) return

      if (visibleVideo.value) {
        visibleVideo.value.pause()
        if (visibleVideo.value.readyState < 1) {
          await waitForEvent(
            visibleVideo.value,
            'loadedmetadata',
            8000,
          ).catch(() => {})
        }
        try {
          visibleVideo.value.currentTime = 0
        } catch (error) {
          // Ignore seek errors while metadata settles.
        }
      }
      application.setupCanvases()
      const firstBlob = await runtime.frameExtractor.capture(
        0,
        captureWidth.value,
        captureHeight.value,
      )
      if (token !== runtime.sessionToken) return
      await application.connectWebSocket()
      if (token !== runtime.sessionToken) {
        application.closeWebSocket()
        return
      }
      const firstPayload = await firstBlob.arrayBuffer()
      runtime.socket.send(
        encodePacket(
          {
            type: 'first_frame',
            width: targetWidth.value,
            height: targetHeight.value,
            total_frames: totalFrames.value,
            fps: settings.fps,
          },
          firstPayload,
        ),
      )
      phase.value = 'ready'
      application.renderReadyOverlay()
      application.log(
        `首帧已发送（${targetWidth.value}×${targetHeight.value}，共 ${totalFrames.value} 帧 @ ${settings.fps}fps）`,
        'ok',
      )
    } catch (error) {
      if (token !== runtime.sessionToken) return
      application.closeWebSocket()
      phase.value = 'error'
      application.log(
        `准备视频失败：${error.message || error}`,
        'error',
      )
    }
  }

  application.resetSessionAndReconnect =
    async function resetSessionAndReconnect() {
      if (!videoFile.value) return
      await application.prepareVideo(videoFile.value)
    }

  application.resendFirstFrameForResolution =
    async function resendFirstFrameForResolution() {
      const token = runtime.sessionToken
      if (
        !runtime.frameExtractor ||
        !runtime.socket ||
        runtime.socket.readyState !== WebSocket.OPEN
      ) {
        return
      }
      const oldWidth = targetWidth.value
      const oldHeight = targetHeight.value
      const newWidth = captureWidth.value
      const newHeight = captureHeight.value
      if (newWidth === oldWidth && newHeight === oldHeight) return
      application.releaseBitmaps()
      runtime.masks = new Map()
      receivedCount.value = 0
      currentIndex.value = 0
      runtime.highestReturned = 0
      runtime.nextSendIndex = 1
      runtime.endStreamSent = false
      runtime.firstPredictedBlob = null
      application.clearOverlay()
      if (promptPoint.value && oldWidth && oldHeight) {
        promptPoint.value = [
          Math.round(
            promptPoint.value[0] * (newWidth / oldWidth),
          ),
          Math.round(
            promptPoint.value[1] * (newHeight / oldHeight),
          ),
        ]
      }
      if (promptBox.value && oldWidth && oldHeight) {
        const [xStart, yStart, xEnd, yEnd] = promptBox.value
        promptBox.value = [
          xStart * (newWidth / oldWidth),
          yStart * (newHeight / oldHeight),
          xEnd * (newWidth / oldWidth),
          yEnd * (newHeight / oldHeight),
        ]
      }
      targetWidth.value = newWidth
      targetHeight.value = newHeight
      runtime.brushHover = null
      application.setupCanvases()
      application.clearMaskCanvas()
      const firstBlob = await runtime.frameExtractor.capture(
        0,
        newWidth,
        newHeight,
      )
      if (token !== runtime.sessionToken) return
      const firstPayload = await firstBlob.arrayBuffer()
      if (token !== runtime.sessionToken) return
      runtime.socket.send(
        encodePacket(
          {
            type: 'first_frame',
            width: newWidth,
            height: newHeight,
            total_frames: totalFrames.value,
            fps: settings.fps,
          },
          firstPayload,
        ),
      )
      application.renderReadyOverlay()
      application.log(
        `首帧分辨率已更新为 ${newWidth}×${newHeight}，已重新发送首帧`,
      )
    }

  application.chooseFile = function chooseFile() {
    if (!fileInput.value) return
    fileInput.value.value = ''
    fileInput.value.click()
  }

  application.acceptFile = function acceptFile(file) {
    if (!file) return
    const isVideo =
      file.type && file.type.startsWith('video/')
    const supportedByName =
      /\.(mp4|m4v|webm|mov|mkv|avi|ogv)$/i.test(file.name || '')
    if (!isVideo && !supportedByName) {
      application.log('请选择视频文件', 'error')
      return
    }
    application.prepareVideo(file)
  }

  application.onFileInput = function onFileInput(event) {
    const file = event.target.files?.[0]
    if (file) application.acceptFile(file)
  }

  application.onWindowDragOver = function onWindowDragOver(event) {
    event.preventDefault()
    if (
      event.dataTransfer &&
      Array.from(event.dataTransfer.types || []).includes('Files')
    ) {
      dragActive.value = true
    }
  }

  application.onWindowDragLeave = function onWindowDragLeave(event) {
    if (!event.relatedTarget) dragActive.value = false
  }

  application.onWindowDrop = function onWindowDrop(event) {
    event.preventDefault()
    dragActive.value = false
    const file = event.dataTransfer?.files?.[0]
    if (file) application.acceptFile(file)
  }
}
