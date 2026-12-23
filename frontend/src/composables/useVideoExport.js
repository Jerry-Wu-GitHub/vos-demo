/**
 * Mask archive and masked-video export actions.
 */
import {
  buildMasksZip,
  colorizeMaskBitmap,
  computeEvenExportSize,
  pickRecordingMime,
  sanitizeBaseName,
  triggerDownload,
} from '../lib/exporting.js'
import { clampValue } from '../lib/timeUtils.js'
import { waitForEvent } from '../lib/videoFrames.js'
import { fixWebmDuration } from '../lib/webm.js'

/**
 * Refresh the colorized mask bitmap for one export frame.
 * @param {Record<string, any>} application Shared application object.
 * @param {number} index Frame index.
 * @returns {Promise<void>}
 */
async function updateExportMask(application, index) {
  const maskState = application.runtime.exportContext.maskState
  if (
    index === maskState.lastMaskIndex &&
    maskState.readyIndex === index
  ) {
    return
  }
  maskState.lastMaskIndex = index
  try {
    const bitmap = await application.getFrameBitmap(index)
    if (maskState.lastMaskIndex !== index) return
    maskState.currentMaskCanvas = bitmap
      ? colorizeMaskBitmap(bitmap)
      : null
    maskState.readyIndex = index
  } catch (error) {
    if (maskState.lastMaskIndex === index) {
      maskState.currentMaskCanvas = null
      maskState.readyIndex = index
    }
  }
}

/**
 * Paint the video frame and its mask at a media time.
 * @param {Record<string, any>} application Shared application object.
 * @param {number} time Current media time in seconds.
 * @returns {void}
 */
function paintExportFrame(application, time) {
  const exportContext = application.runtime.exportContext
  if (!exportContext) return
  const { context, exportVideo, width, height, maskState } =
    exportContext
  context.clearRect(0, 0, width, height)
  context.drawImage(exportVideo, 0, 0, width, height)
  const frameIndex = clampValue(
    application.indexForTime(time),
    0,
    Math.max(0, application.totalFrames.value - 1),
  )
  if (frameIndex !== maskState.lastMaskIndex) {
    updateExportMask(application, frameIndex)
  }
  if (
    maskState.currentMaskCanvas &&
    maskState.readyIndex === frameIndex
  ) {
    context.save()
    context.imageSmoothingEnabled = false
    context.drawImage(
      maskState.currentMaskCanvas,
      0,
      0,
      width,
      height,
    )
    context.restore()
  }
}

/**
 * Attach export and download methods.
 * @param {Record<string, any>} application Shared application object.
 * @returns {void}
 */
export function useVideoExport(application) {
  const {
    settings,
    phase,
    exportingMasks,
    exportingVideo,
    masksExportProgress,
    exportProgress,
    showVideoDownload,
    videoFile,
    videoUrl,
    originalWidth,
    originalHeight,
    totalFrames,
    duration,
    runtime,
  } = application

  application.videoBaseName = function videoBaseName() {
    return sanitizeBaseName(videoFile.value?.name || 'video')
  }

  application.downloadMasks = async function downloadMasks() {
    if (
      exportingMasks.value ||
      phase.value !== 'done' ||
      !videoFile.value
    ) {
      return
    }
    exportingMasks.value = true
    masksExportProgress.value = 0
    application.log('开始导出掩码压缩包…')
    try {
      const zipBlob = await buildMasksZip({
        masks: runtime.masks,
        totalFrames: totalFrames.value,
        videoName: videoFile.value.name,
        originalWidth: originalWidth.value,
        originalHeight: originalHeight.value,
        onProgress: (completed, total) => {
          masksExportProgress.value = total
            ? Math.round((completed / total) * 100)
            : 0
        },
      })
      triggerDownload(
        zipBlob,
        `${application.videoBaseName()}_masks.zip`,
      )
      application.log('掩码压缩包已下载', 'ok')
    } catch (error) {
      application.log(
        `导出掩码失败：${error.message || error}`,
        'error',
      )
    } finally {
      exportingMasks.value = false
    }
  }

  application.exportAnimationTick =
    function exportAnimationTick() {
      const exportContext = runtime.exportContext
      if (!exportContext || !exportContext.drawActive) return
      const time = exportContext.exportVideo.currentTime
      paintExportFrame(application, time)
      const totalDuration =
        Number.isFinite(exportContext.exportVideo.duration) &&
        exportContext.exportVideo.duration > 0
          ? exportContext.exportVideo.duration
          : duration.value
      exportProgress.value = Math.min(
        99,
        Math.round(
          (time / Math.max(0.001, totalDuration)) * 100,
        ),
      )
      runtime.exportAnimationFrameId = requestAnimationFrame(
        application.exportAnimationTick,
      )
    }

  application.startMaskedVideoDownload =
    async function startMaskedVideoDownload(options) {
      showVideoDownload.value = false
      if (
        exportingVideo.value ||
        phase.value !== 'done' ||
        !videoFile.value
      ) {
        return
      }
      const framesPerSecond = Math.max(
        1,
        Math.min(
          60,
          Number(options?.fps) || settings.fps || 6,
        ),
      )
      const resolution =
        Number(options?.resolution) ||
        settings.resolution ||
        480
      exportingVideo.value = true
      exportProgress.value = 0
      application.log(
        `开始导出带掩码视频：${framesPerSecond} fps · ${resolution}P`,
      )
      let exportVideo = null
      let recorder = null
      let stream = null
      const exportContext = {
        drawActive: false,
        recordingStartedAt: 0,
        exportVideo: null,
        context: null,
        width: 0,
        height: 0,
        maskState: {
          lastMaskIndex: 0,
          readyIndex: -1,
          currentMaskCanvas: null,
        },
        chunks: [],
      }
      runtime.exportContext = exportContext
      try {
        const { width, height } = computeEvenExportSize(
          originalWidth.value,
          originalHeight.value,
          resolution,
        )
        const canvas = document.createElement('canvas')
        canvas.width = width
        canvas.height = height
        const context = canvas.getContext('2d')
        exportVideo = document.createElement('video')
        exportVideo.muted = true
        exportVideo.playsInline = true
        exportVideo.preload = 'auto'
        exportVideo.className = 'hidden-video'
        exportVideo.src = videoUrl.value
        document.body.appendChild(exportVideo)
        exportContext.exportVideo = exportVideo
        exportContext.context = context
        exportContext.width = width
        exportContext.height = height
        if (exportVideo.readyState < 1) {
          await waitForEvent(exportVideo, 'loadedmetadata', 8000)
        }
        if (exportVideo.readyState < 2) {
          await waitForEvent(exportVideo, 'loadeddata', 8000).catch(
            () => {},
          )
        }
        const mimeType = pickRecordingMime()
        if (!mimeType) {
          throw new Error('当前浏览器不支持视频录制')
        }
        await updateExportMask(application, 0)

        const canvasStream = canvas.captureStream(framesPerSecond)
        stream = new MediaStream()
        for (const track of canvasStream.getVideoTracks()) {
          stream.addTrack(track)
        }
        const bitrate = Math.min(
          12000000,
          Math.max(
            1500000,
            Math.round(width * height * framesPerSecond * 0.12),
          ),
        )
        recorder = new MediaRecorder(stream, {
          mimeType,
          videoBitsPerSecond: bitrate,
        })
        const chunks = exportContext.chunks
        recorder.ondataavailable = (event) => {
          if (event.data && event.data.size) chunks.push(event.data)
        }
        const stopped = new Promise((resolve, reject) => {
          recorder.onstop = () => resolve()
          recorder.onerror = (event) => {
            reject(event.error || new Error('视频录制失败'))
          }
        })

        paintExportFrame(application, 0)
        const ended = new Promise((resolve, reject) => {
          exportVideo.addEventListener(
            'ended',
            () => resolve(),
            { once: true },
          )
          exportVideo.addEventListener(
            'error',
            () => reject(new Error('视频解码失败')),
            { once: true },
          )
        })
        recorder.start(1000)
        exportContext.recordingStartedAt = performance.now()
        exportContext.drawActive = true
        try {
          await exportVideo.play()
        } catch (error) {
          exportVideo.muted = true
          await exportVideo.play()
        }
        runtime.exportAnimationFrameId = requestAnimationFrame(
          application.exportAnimationTick,
        )
        await ended
        await new Promise((resolve) =>
          setTimeout(
            resolve,
            Math.max(120, Math.ceil(1000 / framesPerSecond)),
          ),
        )
        exportContext.drawActive = false
        if (runtime.exportAnimationFrameId) {
          cancelAnimationFrame(runtime.exportAnimationFrameId)
          runtime.exportAnimationFrameId = 0
        }
        if (recorder.state !== 'inactive') recorder.stop()
        const recordingMilliseconds = Math.max(
          1,
          Math.round(
            performance.now() - exportContext.recordingStartedAt,
          ),
        )
        await stopped
        const rawBlob = new Blob(chunks, { type: mimeType })
        const isMp4 = mimeType.includes('mp4')
        const blob = isMp4
          ? rawBlob
          : await fixWebmDuration(
              rawBlob,
              recordingMilliseconds,
            )
        const extension = isMp4 ? 'mp4' : 'webm'
        triggerDownload(
          blob,
          `${application.videoBaseName()}_masked_${framesPerSecond}fps_${resolution}P.${extension}`,
        )
        exportProgress.value = 100
        application.log('带掩码视频已下载', 'ok')
      } catch (error) {
        exportContext.drawActive = false
        if (runtime.exportAnimationFrameId) {
          cancelAnimationFrame(runtime.exportAnimationFrameId)
          runtime.exportAnimationFrameId = 0
        }
        if (recorder && recorder.state !== 'inactive') {
          try {
            recorder.stop()
          } catch (stopError) {
            // Ignore recorder stop errors during cleanup.
          }
        }
        if (stream) {
          for (const track of stream.getTracks()) track.stop()
        }
        application.log(
          `导出视频失败：${error.message || error}`,
          'error',
        )
      } finally {
        exportingVideo.value = false
        runtime.exportContext = null
        if (exportVideo) {
          try {
            exportVideo.pause()
            exportVideo.removeAttribute('src')
            exportVideo.load()
            exportVideo.remove()
          } catch (error) {
            // Ignore cleanup errors for the temporary video element.
          }
        }
      }
    }
}
