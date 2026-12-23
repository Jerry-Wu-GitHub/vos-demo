/**
 * Video event waiting and frame extraction helpers.
 */

/**
 * Wait for one media event, rejecting on error or timeout.
 * @param {EventTarget} target Event source element.
 * @param {string} eventName Event name to wait for.
 * @param {number} timeoutMilliseconds Timeout in milliseconds, 0 disables.
 * @returns {Promise<Event>} Resolved event object.
 */
export function waitForEvent(target, eventName, timeoutMilliseconds = 5000) {
  return new Promise((resolve, reject) => {
    let timer = null
    const cleanup = () => {
      target.removeEventListener(eventName, onEvent)
      target.removeEventListener('error', onError)
      if (timer) clearTimeout(timer)
    }
    const onEvent = (event) => {
      cleanup()
      resolve(event)
    }
    const onError = () => {
      cleanup()
      reject(new Error(`video event error: ${eventName}`))
    }
    target.addEventListener(eventName, onEvent, { once: true })
    target.addEventListener('error', onError, { once: true })
    if (timeoutMilliseconds > 0) {
      timer = setTimeout(() => {
        cleanup()
        reject(new Error(`timeout waiting for ${eventName}`))
      }, timeoutMilliseconds)
    }
  })
}

/**
 * Extract JPEG frame blobs by seeking a video element sequentially.
 */
export class FrameExtractor {
  /**
   * Create a frame extractor bound to or owning a hidden video element.
   * @param {HTMLVideoElement | null} videoElement Optional video element.
   */
  constructor(videoElement = null) {
    if (videoElement) {
      this.video = videoElement
      this.ownsVideo = false
    } else {
      this.video = document.createElement('video')
      this.video.muted = true
      this.video.playsInline = true
      this.video.preload = 'auto'
      this.video.className = 'hidden-video'
      document.body.appendChild(this.video)
      this.ownsVideo = true
    }
    this.queue = Promise.resolve()
    this.canvas = document.createElement('canvas')
    this.context = this.canvas.getContext('2d', {
      willReadFrequently: false,
    })
  }

  /**
   * Release video resources created by this extractor.
   * @returns {void}
   */
  dispose() {
    try {
      this.video.pause()
      this.video.removeAttribute('src')
      this.video.load()
    } catch (error) {
      // Ignore unload errors on partially initialized video.
    }
    if (this.ownsVideo && this.video.parentNode) {
      this.video.parentNode.removeChild(this.video)
    }
  }

  /**
   * Load a video URL and wait until metadata and data are available.
   * @param {string} url Object URL for the video.
   * @returns {Promise<void>}
   */
  async load(url) {
    this.video.pause()
    this.video.src = url
    this.video.load()
    if (this.video.readyState < 1) {
      await waitForEvent(this.video, 'loadedmetadata', 8000)
    }
    if (this.video.readyState < 2) {
      await waitForEvent(this.video, 'loadeddata', 8000).catch(
        () => {},
      )
    }
  }

  /**
   * Seek the video to a target media time.
   * @param {number} time Target time in seconds.
   * @returns {Promise<void>}
   */
  async seek(time) {
    const videoDuration = Number.isFinite(this.video.duration)
      ? this.video.duration
      : time
    const targetTime = Math.max(
      0,
      Math.min(time, Math.max(0, videoDuration - 0.001)),
    )
    if (
      Math.abs(this.video.currentTime - targetTime) < 0.0005 &&
      this.video.readyState >= 2
    ) {
      return
    }
    const seeked = waitForEvent(this.video, 'seeked', 4000)
    this.video.currentTime = targetTime
    await seeked
    if (this.video.readyState < 2) {
      await waitForEvent(this.video, 'loadeddata', 4000).catch(
        () => {},
      )
    }
  }

  /**
   * Capture one frame as an encoded image blob.
   * @param {number} time Frame timestamp in seconds.
   * @param {number} width Output width in pixels.
   * @param {number} height Output height in pixels.
   * @param {string} mimeType Output MIME type.
   * @param {number} quality Encoder quality between 0 and 1.
   * @returns {Promise<Blob>} Encoded frame blob.
   */
  capture(
    time,
    width,
    height,
    mimeType = 'image/jpeg',
    quality = 0.86,
  ) {
    const captureTask = async () => {
      await this.seek(time <= 0 ? 0 : time)
      this.canvas.width = width
      this.canvas.height = height
      this.context.drawImage(this.video, 0, 0, width, height)
      return await new Promise((resolve, reject) => {
        this.canvas.toBlob((blob) => {
          if (blob) resolve(blob)
          else reject(new Error('failed to encode frame'))
        }, mimeType, quality)
      })
    }
    const nextTask = this.queue.then(captureTask, captureTask)
    this.queue = nextTask.catch(() => {})
    return nextTask
  }
}
