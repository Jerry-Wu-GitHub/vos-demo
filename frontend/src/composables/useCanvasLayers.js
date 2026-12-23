/**
 * Canvas layer setup and overlay rendering for prompts and masks.
 */

/**
 * Attach overlay and mask canvas helper methods.
 * @param {Record<string, any>} application Shared application object.
 * @returns {void}
 */
export function useCanvasLayers(application) {
  const {
    overlayCanvas,
    targetWidth,
    targetHeight,
    promptMode,
    promptPoint,
    promptBox,
    maskHasContent,
    phase,
    brushErase,
    brushSize,
    runtime,
  } = application

  application.clearOverlay = function clearOverlay() {
    if (!overlayCanvas.value) return
    const context = overlayCanvas.value.getContext('2d')
    context.clearRect(
      0,
      0,
      overlayCanvas.value.width,
      overlayCanvas.value.height,
    )
  }

  application.ensureOverlayContext = function ensureOverlayContext() {
    if (!overlayCanvas.value) return null
    if (!runtime.overlayContext) {
      runtime.overlayContext = overlayCanvas.value.getContext('2d')
    }
    return runtime.overlayContext
  }

  application.releaseBitmaps = function releaseBitmaps() {
    for (const bitmap of runtime.bitmaps.values()) {
      if (bitmap && bitmap.close) bitmap.close()
    }
    runtime.bitmaps.clear()
    runtime.bitmapOrder = []
  }

  application.resetMaskCanvas = function resetMaskCanvas() {
    if (!runtime.maskCanvas || !runtime.maskContext) return
    runtime.maskContext.clearRect(
      0,
      0,
      runtime.maskCanvas.width,
      runtime.maskCanvas.height,
    )
    maskHasContent.value = false
  }

  application.setupCanvases = function setupCanvases() {
    const overlay = overlayCanvas.value
    if (!overlay) return
    const width = Math.max(1, targetWidth.value)
    const height = Math.max(1, targetHeight.value)
    overlay.width = width
    overlay.height = height
    runtime.overlayContext = overlay.getContext('2d')

    runtime.maskCanvas = document.createElement('canvas')
    runtime.maskCanvas.width = width
    runtime.maskCanvas.height = height
    runtime.maskContext = runtime.maskCanvas.getContext('2d')

    runtime.tintCanvas = document.createElement('canvas')
    runtime.tintCanvas.width = width
    runtime.tintCanvas.height = height
    runtime.tintContext = runtime.tintCanvas.getContext('2d')

    runtime.decodeCanvas = document.createElement('canvas')
    runtime.decodeCanvas.width = width
    runtime.decodeCanvas.height = height
    runtime.decodeContext = runtime.decodeCanvas.getContext('2d', {
      willReadFrequently: true,
    })

    application.clearMaskCanvas()
    application.clearOverlay()
  }

  application.drawTintedMask = function drawTintedMask() {
    const context = application.ensureOverlayContext()
    if (
      !context ||
      !runtime.maskCanvas ||
      !runtime.tintCanvas ||
      !runtime.tintContext
    ) {
      return
    }
    const width = overlayCanvas.value.width
    const height = overlayCanvas.value.height
    runtime.tintContext.clearRect(0, 0, width, height)
    runtime.tintContext.globalCompositeOperation = 'source-over'
    runtime.tintContext.drawImage(
      runtime.maskCanvas,
      0,
      0,
      width,
      height,
    )
    runtime.tintContext.globalCompositeOperation = 'source-in'
    runtime.tintContext.fillStyle = 'rgb(77, 208, 225)'
    runtime.tintContext.fillRect(0, 0, width, height)
    runtime.tintContext.globalCompositeOperation = 'source-over'

    context.clearRect(0, 0, width, height)
    context.save()
    context.globalAlpha = 0.5
    context.drawImage(runtime.tintCanvas, 0, 0)
    context.restore()
  }

  application.brushVisible = function brushVisible() {
    return (
      phase.value === 'editing' ||
      (phase.value === 'ready' && promptMode.value === 'mask')
    )
  }

  application.drawBrushCursor = function drawBrushCursor(context) {
    if (!context || !runtime.brushHover || !application.brushVisible()) {
      return
    }
    const [cursorX, cursorY] = runtime.brushHover
    const radius = Math.max(2, brushSize.value / 2)
    const strokeColor = brushErase.value
      ? 'rgb(255, 92, 122)'
      : 'rgb(77, 208, 225)'
    const fillColor = brushErase.value
      ? 'rgba(255, 92, 122, 0.18)'
      : 'rgba(77, 208, 225, 0.18)'
    context.save()
    context.beginPath()
    context.arc(cursorX, cursorY, radius, 0, Math.PI * 2)
    context.fillStyle = fillColor
    context.fill()
    context.lineWidth = 4
    context.strokeStyle = 'rgba(0, 0, 0, 0.55)'
    context.stroke()
    context.lineWidth = 2
    context.strokeStyle = strokeColor
    context.stroke()
    context.beginPath()
    context.arc(
      cursorX,
      cursorY,
      Math.max(1.5, Math.min(3, radius / 4)),
      0,
      Math.PI * 2,
    )
    context.fillStyle = strokeColor
    context.fill()
    context.restore()
  }

  application.renderReadyOverlay = function renderReadyOverlay() {
    const context = application.ensureOverlayContext()
    if (!context) return
    application.clearOverlay()
    if (promptMode.value === 'mask') {
      if (maskHasContent.value) application.drawTintedMask()
      application.drawBrushCursor(context)
      return
    }
    if (promptMode.value === 'point' && promptPoint.value) {
      const [pointX, pointY] = promptPoint.value
      context.save()
      context.strokeStyle = 'rgb(77, 208, 225)'
      context.fillStyle = 'rgba(77, 208, 225, 0.25)'
      context.lineWidth = Math.max(
        2,
        overlayCanvas.value.width / 320,
      )
      context.beginPath()
      context.arc(
        pointX,
        pointY,
        Math.max(10, overlayCanvas.value.width / 80),
        0,
        Math.PI * 2,
      )
      context.fill()
      context.stroke()
      context.beginPath()
      context.moveTo(pointX - 16, pointY)
      context.lineTo(pointX + 16, pointY)
      context.moveTo(pointX, pointY - 16)
      context.lineTo(pointX, pointY + 16)
      context.stroke()
      context.restore()
    }
    if (promptMode.value === 'box' && promptBox.value) {
      const [xStart, yStart, xEnd, yEnd] = promptBox.value
      context.save()
      context.strokeStyle = 'rgb(77, 208, 225)'
      context.fillStyle = 'rgba(77, 208, 225, 0.12)'
      context.lineWidth = Math.max(
        2,
        overlayCanvas.value.width / 320,
      )
      context.setLineDash([8, 6])
      const boxX = Math.min(xStart, xEnd)
      const boxY = Math.min(yStart, yEnd)
      const boxWidth = Math.abs(xEnd - xStart)
      const boxHeight = Math.abs(yEnd - yStart)
      context.fillRect(boxX, boxY, boxWidth, boxHeight)
      context.strokeRect(boxX, boxY, boxWidth, boxHeight)
      context.restore()
    }
  }

  application.renderMaskEditingOverlay =
    function renderMaskEditingOverlay() {
      application.clearOverlay()
      application.drawTintedMask()
      application.drawBrushCursor(
        application.ensureOverlayContext(),
      )
    }

  application.renderOverlay = function renderOverlay() {
    if (phase.value === 'ready') application.renderReadyOverlay()
    else if (phase.value === 'editing') {
      application.renderMaskEditingOverlay()
    }
  }
}
