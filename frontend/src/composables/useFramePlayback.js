/**
 * Mask bitmap caching, overlay painting and timeline playback controls.
 */
import { maskPalette } from '../constants.js'
import { clampValue } from '../lib/timeUtils.js'

/**
 * Attach frame display, bitmap cache and playback methods.
 * @param {Record<string, any>} application Shared application object.
 * @returns {void}
 */
export function useFramePlayback(application) {
  const {
    phase,
    totalFrames,
    currentIndex,
    frameTimes,
    duration,
    visibleVideo,
    playing,
    overlayCanvas,
    runtime,
  } = application

  application.clearCacheEntry = function clearCacheEntry(index) {
    const bitmap = runtime.bitmaps.get(index)
    if (bitmap && bitmap.close) bitmap.close()
    runtime.bitmaps.delete(index)
    runtime.bitmapOrder = runtime.bitmapOrder.filter(
      (item) => item !== index,
    )
  }

  application.getFrameBitmap = async function getFrameBitmap(index) {
    if (runtime.bitmaps.has(index)) {
      runtime.bitmapOrder = runtime.bitmapOrder.filter(
        (item) => item !== index,
      )
      runtime.bitmapOrder.push(index)
      return runtime.bitmaps.get(index)
    }
    const blob = runtime.masks.get(index)
    if (!blob) return null
    const bitmap = await createImageBitmap(blob)
    runtime.bitmaps.set(index, bitmap)
    runtime.bitmapOrder.push(index)
    while (runtime.bitmapOrder.length > 60) {
      const oldestIndex = runtime.bitmapOrder.shift()
      const oldestBitmap = runtime.bitmaps.get(oldestIndex)
      if (oldestBitmap && oldestBitmap.close) oldestBitmap.close()
      runtime.bitmaps.delete(oldestIndex)
    }
    return bitmap
  }

  application.putFrameOverlay = function putFrameOverlay(bitmap) {
    const context = application.ensureOverlayContext()
    if (
      !context ||
      !runtime.decodeContext ||
      !runtime.decodeCanvas
    ) {
      return
    }
    const width = overlayCanvas.value.width
    const height = overlayCanvas.value.height
    runtime.decodeContext.clearRect(0, 0, width, height)
    runtime.decodeContext.drawImage(bitmap, 0, 0, width, height)
    const sourceData = runtime.decodeContext.getImageData(
      0,
      0,
      width,
      height,
    ).data
    const outputImage = context.createImageData(width, height)
    const destinationData = outputImage.data
    for (
      let pixelIndex = 0;
      pixelIndex < sourceData.length;
      pixelIndex += 4
    ) {
      const value = sourceData[pixelIndex]
      if (value > 0) {
        const objectId = value === 255 ? 1 : value
        const color =
          maskPalette[(objectId - 1) % maskPalette.length]
        destinationData[pixelIndex] = color[0]
        destinationData[pixelIndex + 1] = color[1]
        destinationData[pixelIndex + 2] = color[2]
        destinationData[pixelIndex + 3] = 138
      }
    }
    context.clearRect(0, 0, width, height)
    context.putImageData(outputImage, 0, 0)
  }

  application.displayFrame =
    async function displayFrame(index, options = {}) {
      const { seek = true } = options
      if (!totalFrames.value) return
      const targetIndex = clampValue(
        Math.round(index),
        0,
        totalFrames.value - 1,
      )
      currentIndex.value = targetIndex
      if (
        seek &&
        visibleVideo.value &&
        visibleVideo.value.readyState >= 1
      ) {
        const frameTime = frameTimes.value[targetIndex] ?? 0
        const seekTime = Math.min(
          Math.max(
            0,
            (visibleVideo.value.duration || duration.value) - 0.001,
          ),
          Math.max(0, frameTime),
        )
        if (
          Math.abs(visibleVideo.value.currentTime - seekTime) > 0.004
        ) {
          try {
            visibleVideo.value.currentTime = seekTime
          } catch (error) {
            // Ignore transient seek errors while metadata loads.
          }
        }
      }
      if (phase.value === 'ready') {
        application.renderReadyOverlay()
        return
      }
      if (phase.value === 'editing') {
        application.renderMaskEditingOverlay()
        return
      }
      if (phase.value === 'warming' || phase.value === 'preparing') {
        application.clearOverlay()
        return
      }
      const token = ++runtime.drawToken
      if (runtime.masks.has(targetIndex)) {
        const bitmap = await application.getFrameBitmap(targetIndex)
        if (token !== runtime.drawToken) return
        if (bitmap) {
          application.putFrameOverlay(bitmap)
          return
        }
      }
      if (token === runtime.drawToken) application.clearOverlay()
    }

  application.pausePlayback = function pausePlayback() {
    playing.value = false
    if (runtime.animationFrameId) {
      cancelAnimationFrame(runtime.animationFrameId)
      runtime.animationFrameId = 0
    }
    if (visibleVideo.value) {
      try {
        visibleVideo.value.pause()
      } catch (error) {
        // Ignore pause errors on unloaded video elements.
      }
    }
  }

  application.playbackTick = function playbackTick() {
    if (
      !playing.value ||
      !visibleVideo.value ||
      visibleVideo.value.ended
    ) {
      playing.value = false
      return
    }
    const frameIndex = clampValue(
      application.indexForTime(visibleVideo.value.currentTime),
      0,
      totalFrames.value - 1,
    )
    if (frameIndex !== currentIndex.value) {
      currentIndex.value = frameIndex
      application.displayFrame(frameIndex, { seek: false })
    }
    runtime.animationFrameId = requestAnimationFrame(
      application.playbackTick,
    )
  }

  application.togglePlay = function togglePlay() {
    if (phase.value !== 'done') return
    const video = visibleVideo.value
    if (!video) return
    if (playing.value) {
      application.pausePlayback()
      return
    }
    if (
      video.ended ||
      video.currentTime >= Math.max(0, video.duration - 0.01)
    ) {
      video.currentTime = 0
    }
    playing.value = true
    video.play().then(() => {
      runtime.animationFrameId = requestAnimationFrame(
        application.playbackTick,
      )
    }).catch((error) => {
      playing.value = false
      application.log(
        `播放失败：${error.message || error}`,
        'error',
      )
    })
  }

  application.onVideoEnded = function onVideoEnded() {
    application.pausePlayback()
  }

  application.onSliderInput = function onSliderInput(event) {
    application.pausePlayback()
    const frameIndex = Number(event.target.value)
    application.displayFrame(frameIndex, { seek: true })
  }

  application.onVisibleMetadata = function onVisibleMetadata() {
    if (!visibleVideo.value) return
    visibleVideo.value.pause()
    try {
      visibleVideo.value.currentTime = 0
    } catch (error) {
      // Ignore seek errors before the video is seekable.
    }
  }
}
