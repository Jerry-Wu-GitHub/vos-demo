export function waitForEvent(target, name, timeoutMs = 5000) {
  return new Promise((resolve, reject) => {
    let timer = null
    const onEvent = (event) => {
      cleanup()
      resolve(event)
    }
    const onError = () => {
      cleanup()
      reject(new Error(`video event error: ${name}`))
    }
    const cleanup = () => {
      target.removeEventListener(name, onEvent)
      target.removeEventListener('error', onError)
      if (timer) clearTimeout(timer)
    }
    target.addEventListener(name, onEvent, { once: true })
    target.addEventListener('error', onError, { once: true })
    if (timeoutMs > 0) {
      timer = setTimeout(() => {
        cleanup()
        reject(new Error(`timeout waiting for ${name}`))
      }, timeoutMs)
    }
  })
}

export class FrameExtractor {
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
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: false })
  }

  dispose() {
    try {
      this.video.pause()
      this.video.removeAttribute('src')
      this.video.load()
    } catch (error) {
      // ignore
    }
    if (this.ownsVideo && this.video.parentNode) {
      this.video.parentNode.removeChild(this.video)
    }
  }

  async load(url) {
    this.video.pause()
    this.video.src = url
    this.video.load()
    if (this.video.readyState < 1) {
      await waitForEvent(this.video, 'loadedmetadata', 8000)
    }
    if (this.video.readyState < 2) {
      await waitForEvent(this.video, 'loadeddata', 8000).catch(() => {})
    }
  }

  async seek(time) {
    const duration = Number.isFinite(this.video.duration) ? this.video.duration : time
    const target = Math.max(0, Math.min(time, Math.max(0, duration - 0.001)))
    if (Math.abs(this.video.currentTime - target) < 0.0005 && this.video.readyState >= 2) {
      return
    }
    const done = waitForEvent(this.video, 'seeked', 4000)
    this.video.currentTime = target
    await done
    if (this.video.readyState < 2) {
      await waitForEvent(this.video, 'loadeddata', 4000).catch(() => {})
    }
  }

  capture(index, fps, width, height, mime = 'image/jpeg', quality = 0.86) {
    const task = async () => {
      const time = index <= 0 ? 0 : index / fps
      await this.seek(time)
      this.canvas.width = width
      this.canvas.height = height
      this.ctx.drawImage(this.video, 0, 0, width, height)
      return await new Promise((resolve, reject) => {
        this.canvas.toBlob((blob) => {
          if (blob) resolve(blob)
          else reject(new Error('failed to encode frame'))
        }, mime, quality)
      })
    }
    const next = this.queue.then(task, task)
    this.queue = next.catch(() => {})
    return next
  }
}
