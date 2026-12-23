/**
 * First-frame mask editing: brush painting, mask import/export and prompts.
 */
import { clampValue } from '../lib/timeUtils.js'

/**
 * Attach mask editing and pointer interaction methods.
 * @param {Record<string, any>} application Shared application object.
 * @returns {void}
 */
export function useMaskEditing(application) {
  const {
    overlayCanvas,
    targetWidth,
    targetHeight,
    phase,
    promptMode,
    promptPoint,
    promptBox,
    brushErase,
    brushSize,
    maskHasContent,
    promptLocked,
    runtime,
  } = application

  application.blobToMaskCanvas = async function blobToMaskCanvas(blob) {
    const token = ++runtime.maskLoadToken
    if (
      !runtime.maskCanvas ||
      !runtime.maskContext ||
      !runtime.decodeCanvas ||
      !runtime.decodeContext
    ) {
      return false
    }
    let bitmap = null
    try {
      bitmap = await createImageBitmap(blob)
      if (token !== runtime.maskLoadToken) return false
      const width = runtime.maskCanvas.width
      const height = runtime.maskCanvas.height
      runtime.decodeContext.clearRect(0, 0, width, height)
      runtime.decodeContext.drawImage(bitmap, 0, 0, width, height)
      const sourceData = runtime.decodeContext.getImageData(
        0,
        0,
        width,
        height,
      ).data
      const outputImage = runtime.maskContext.createImageData(
        width,
        height,
      )
      const destinationData = outputImage.data
      let hasContent = false
      for (
        let pixelIndex = 0;
        pixelIndex < sourceData.length;
        pixelIndex += 4
      ) {
        if (sourceData[pixelIndex] > 0) {
          destinationData[pixelIndex] = 255
          destinationData[pixelIndex + 1] = 255
          destinationData[pixelIndex + 2] = 255
          destinationData[pixelIndex + 3] = 255
          hasContent = true
        }
      }
      if (token !== runtime.maskLoadToken) return false
      runtime.maskContext.clearRect(0, 0, width, height)
      runtime.maskContext.putImageData(outputImage, 0, 0)
      maskHasContent.value = hasContent
      return hasContent
    } catch (error) {
      application.log(
        `掩码加载失败：${error.message || error}`,
        'error',
      )
      return false
    } finally {
      if (bitmap && bitmap.close) bitmap.close()
    }
  }

  application.importPredictedMask =
    async function importPredictedMask() {
      if (!runtime.firstPredictedBlob) return
      const loaded = await application.blobToMaskCanvas(
        runtime.firstPredictedBlob,
      )
      if (phase.value === 'editing') {
        application.renderMaskEditingOverlay()
        if (!loaded) application.log('首帧预测掩码为空', 'warn')
      }
    }

  application.restorePredictedMask =
    function restorePredictedMask() {
      if (!runtime.firstPredictedBlob) return
      application.importPredictedMask()
    }

  application.clearMaskCanvas = function clearMaskCanvas() {
    application.resetMaskCanvas()
    application.renderOverlay()
  }

  application.setPromptMode = function setPromptMode(mode) {
    if (promptLocked.value) return
    promptMode.value = mode
    runtime.pointerState = null
    runtime.brushHover = null
    application.renderReadyOverlay()
  }

  application.eventToCanvas = function eventToCanvas(event) {
    const canvas = overlayCanvas.value
    const rect = canvas.getBoundingClientRect()
    const x =
      ((event.clientX - rect.left) * canvas.width) /
      Math.max(1, rect.width)
    const y =
      ((event.clientY - rect.top) * canvas.height) /
      Math.max(1, rect.height)
    return [
      clampValue(x, 0, canvas.width),
      clampValue(y, 0, canvas.height),
    ]
  }

  application.paintMaskPoint = function paintMaskPoint(x, y) {
    const context = runtime.maskContext
    if (!context) return
    context.save()
    context.globalCompositeOperation = brushErase.value
      ? 'destination-out'
      : 'source-over'
    context.fillStyle = 'rgba(255,255,255,1)'
    context.strokeStyle = 'rgba(255,255,255,1)'
    context.lineWidth = brushSize.value
    context.lineCap = 'round'
    context.lineJoin = 'round'
    if (runtime.pointerState && runtime.pointerState.last) {
      context.beginPath()
      context.moveTo(
        runtime.pointerState.last[0],
        runtime.pointerState.last[1],
      )
      context.lineTo(x, y)
      context.stroke()
    }
    context.beginPath()
    context.arc(
      x,
      y,
      Math.max(1, brushSize.value / 2),
      0,
      Math.PI * 2,
    )
    context.fill()
    context.restore()
  }

  application.onCanvasPointerDown =
    function onCanvasPointerDown(event) {
      if (!application.overlayInteractive.value) return
      const canvas = overlayCanvas.value
      try {
        canvas.setPointerCapture(event.pointerId)
      } catch (error) {
        // Pointer capture is best-effort across browsers.
      }
      const [x, y] = application.eventToCanvas(event)
      runtime.brushHover = [x, y]
      if (phase.value === 'ready') {
        if (promptMode.value === 'point') {
          promptPoint.value = [Math.round(x), Math.round(y)]
          application.renderReadyOverlay()
          return
        }
        if (promptMode.value === 'box') {
          promptBox.value = [x, y, x, y]
          runtime.pointerState = { type: 'box', start: [x, y] }
          application.renderReadyOverlay()
          return
        }
        if (promptMode.value === 'mask') {
          runtime.pointerState = { type: 'brush', last: [x, y] }
          application.paintMaskPoint(x, y)
          maskHasContent.value = true
          application.renderMaskEditingOverlay()
        }
        return
      }
      if (phase.value === 'editing') {
        runtime.pointerState = { type: 'brush', last: [x, y] }
        application.paintMaskPoint(x, y)
        maskHasContent.value = true
        application.renderMaskEditingOverlay()
      }
    }

  application.onCanvasPointerMove =
    function onCanvasPointerMove(event) {
      const [x, y] = application.eventToCanvas(event)
      if (application.brushVisible()) {
        runtime.brushHover = [x, y]
        if (!runtime.pointerState) {
          application.renderMaskEditingOverlay()
        }
      }
      if (!runtime.pointerState) return
      if (runtime.pointerState.type === 'box') {
        runtime.pointerState.end = [x, y]
        promptBox.value = [
          runtime.pointerState.start[0],
          runtime.pointerState.start[1],
          x,
          y,
        ]
        application.renderReadyOverlay()
        return
      }
      if (runtime.pointerState.type === 'brush') {
        application.paintMaskPoint(x, y)
        runtime.pointerState.last = [x, y]
        maskHasContent.value = true
        application.renderMaskEditingOverlay()
      }
    }

  application.onCanvasPointerUp = function onCanvasPointerUp(event) {
    if (!runtime.pointerState) return
    try {
      overlayCanvas.value?.releasePointerCapture(event.pointerId)
    } catch (error) {
      // Pointer capture release is best-effort across browsers.
    }
    const [x, y] = application.eventToCanvas(event)
    if (application.brushVisible()) runtime.brushHover = [x, y]
    if (runtime.pointerState.type === 'box') {
      const box = promptBox.value
      if (
        box &&
        (Math.abs(box[2] - box[0]) < 2 ||
          Math.abs(box[3] - box[1]) < 2)
      ) {
        promptBox.value = null
      }
      runtime.pointerState = null
      application.renderReadyOverlay()
      return
    }
    runtime.pointerState = null
    if (application.brushVisible()) {
      application.renderMaskEditingOverlay()
    }
  }

  application.onCanvasPointerLeave =
    function onCanvasPointerLeave() {
      if (runtime.pointerState) return
      if (!runtime.brushHover) return
      runtime.brushHover = null
      if (phase.value === 'editing') {
        application.renderMaskEditingOverlay()
      } else if (phase.value === 'ready') {
        application.renderReadyOverlay()
      }
    }

  application.exportMaskBlob = function exportMaskBlob() {
    return new Promise((resolve, reject) => {
      const canvas = document.createElement('canvas')
      canvas.width = Math.max(1, targetWidth.value)
      canvas.height = Math.max(1, targetHeight.value)
      const context = canvas.getContext('2d')
      context.fillStyle = '#000000'
      context.fillRect(0, 0, canvas.width, canvas.height)
      if (runtime.maskCanvas) {
        context.drawImage(
          runtime.maskCanvas,
          0,
          0,
          canvas.width,
          canvas.height,
        )
      }
      canvas.toBlob((blob) => {
        if (blob) resolve(blob)
        else reject(new Error('掩码导出失败'))
      }, 'image/png')
    })
  }
}
