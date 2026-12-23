/**
 * User-triggered inference actions: start, confirm mask and rerun.
 */
import { blobToBase64, encodePacket } from '../lib/protocol.js'

/**
 * Attach inference action methods.
 * @param {Record<string, any>} application Shared application object.
 * @returns {void}
 */
export function useInferenceActions(application) {
  const {
    settings,
    baseModel,
    scheme,
    promptMode,
    textPrompt,
    promptPoint,
    promptBox,
    maskHasContent,
    phase,
    warmingText,
    runBaseModel,
    runScheme,
    hasConfirmedMask,
    frameTimes,
    totalFrames,
    duration,
    currentIndex,
    receivedCount,
    videoFile,
    targetWidth,
    targetHeight,
    runtime,
  } = application

  application.startSession = async function startSession() {
    if (!application.canStart.value) return
    const token = runtime.sessionToken
    if (
      !runtime.socket ||
      runtime.socket.readyState !== WebSocket.OPEN
    ) {
      application.log('WebSocket 未连接', 'error')
      return
    }
    try {
      const prompt = { mode: promptMode.value }
      if (promptMode.value === 'point') {
        prompt.point = [
          Number(promptPoint.value[0].toFixed(1)),
          Number(promptPoint.value[1].toFixed(1)),
        ]
      } else if (promptMode.value === 'box') {
        const box = promptBox.value
        const xStart = Math.min(box[0], box[2])
        const xEnd = Math.max(box[0], box[2])
        const yStart = Math.min(box[1], box[3])
        const yEnd = Math.max(box[1], box[3])
        prompt.box = [xStart, yStart, xEnd, yEnd].map((value) =>
          Number(value.toFixed(1)),
        )
      } else if (promptMode.value === 'text') {
        prompt.text = textPrompt.value.trim()
      } else if (promptMode.value === 'mask') {
        const blob = await application.exportMaskBlob()
        if (token !== runtime.sessionToken) return
        prompt.mask_png_base64 = await blobToBase64(blob)
      }
      if (token !== runtime.sessionToken) return
      runBaseModel.value = baseModel.value
      runScheme.value = scheme.value
      phase.value = 'warming'
      warmingText.value = '正在预热模型…'
      application.clearOverlay()
      runtime.socket.send(
        JSON.stringify({
          type: 'start',
          base_model: baseModel.value,
          scheme: scheme.value,
          prompt,
        }),
      )
      application.log(
        `已发送开始请求：${application.baseModelName(baseModel.value)} · ${application.schemeName(scheme.value)} · ${application.phaseName(promptMode.value)}`,
      )
    } catch (error) {
      application.log(
        `发送开始请求失败：${error.message || error}`,
        'error',
      )
    }
  }

  application.confirmMask = async function confirmMask() {
    if (phase.value !== 'editing' || !maskHasContent.value) return
    if (
      !runtime.socket ||
      runtime.socket.readyState !== WebSocket.OPEN
    ) {
      application.log('WebSocket 未连接', 'error')
      return
    }
    const token = runtime.sessionToken
    try {
      const blob = await application.exportMaskBlob()
      if (token !== runtime.sessionToken) return
      const payload = await blob.arrayBuffer()
      runtime.confirmedMaskBlob = blob
      hasConfirmedMask.value = true
      runtime.masks.set(0, blob)
      application.clearCacheEntry(0)
      receivedCount.value = runtime.masks.size
      runtime.socket.send(
        encodePacket(
          {
            type: 'confirm_mask',
            width: targetWidth.value,
            height: targetHeight.value,
          },
          payload,
        ),
      )
      phase.value = 'running'
      application.log(
        '已确认首帧掩码，等待后端逐帧返回结果…',
        'ok',
      )
      application.displayFrame(0, { seek: false })
      application.maybeFinishStream()
    } catch (error) {
      application.log(
        `确认掩码失败：${error.message || error}`,
        'error',
      )
    }
  }

  application.rerunWithMask = async function rerunWithMask() {
    if (
      !application.canRerun.value ||
      !runtime.confirmedMaskBlob ||
      !videoFile.value
    ) {
      return
    }
    const maskBlob = runtime.confirmedMaskBlob
    const newBaseModel = baseModel.value
    const newScheme = scheme.value
    const token = ++runtime.sessionToken
    application.pausePlayback()
    application.closeWebSocket()
    application.resetMediaState()
    runBaseModel.value = newBaseModel
    runScheme.value = newScheme
    runtime.confirmedMaskBlob = maskBlob
    hasConfirmedMask.value = true
    frameTimes.value = application.buildInitialSchedule(
      duration.value,
      settings.fps,
    )
    totalFrames.value = frameTimes.value.length
    currentIndex.value = 0
    runtime.highestReturned = 0
    runtime.nextSendIndex = 1
    runtime.masks = new Map()
    runtime.masks.set(0, maskBlob)
    receivedCount.value = 1
    application.resetMaskCanvas()
    application.clearOverlay()
    phase.value = 'warming'
    application.log(
      `使用相同首帧掩码重新推理：${application.baseModelName(newBaseModel)} · ${application.schemeName(newScheme)}`,
      'ok',
    )
    try {
      if (!runtime.frameExtractor) {
        throw new Error('视频帧提取器未就绪')
      }
      const firstBlob = await runtime.frameExtractor.capture(
        0,
        targetWidth.value,
        targetHeight.value,
      )
      if (token !== runtime.sessionToken) return
      await application.connectWebSocket()
      if (token !== runtime.sessionToken) {
        application.closeWebSocket()
        return
      }
      const firstPayload = await firstBlob.arrayBuffer()
      if (token !== runtime.sessionToken) return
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
      const maskPayload = await maskBlob.arrayBuffer()
      if (token !== runtime.sessionToken) return
      runtime.socket.send(
        encodePacket(
          {
            type: 'start_with_mask',
            base_model: newBaseModel,
            scheme: newScheme,
            width: targetWidth.value,
            height: targetHeight.value,
          },
          maskPayload,
        ),
      )
      phase.value = 'running'
      application.displayFrame(0, { seek: true })
      application.startPump()
      application.maybeFinishStream()
    } catch (error) {
      if (token !== runtime.sessionToken) return
      application.closeWebSocket()
      phase.value = 'error'
      application.log(
        `重新推理失败：${error.message || error}`,
        'error',
      )
    }
  }
}
