/**
 * Component lifecycle registration and window drag/drop listeners.
 */
import { onBeforeUnmount, onMounted, watch } from 'vue'

/**
 * Register watchers, mount listeners and unmount cleanup.
 * @param {Record<string, any>} application Shared application object.
 * @returns {void}
 */
export function useLifecycle(application) {
  const { brushSize, brushErase, videoUrl, runtime } = application

  watch([brushSize, brushErase], () => {
    if (application.brushVisible()) application.renderOverlay()
  })

  onMounted(() => {
    window.addEventListener('dragover', application.onWindowDragOver)
    window.addEventListener(
      'dragleave',
      application.onWindowDragLeave,
    )
    window.addEventListener('drop', application.onWindowDrop)
  })

  onBeforeUnmount(() => {
    runtime.sessionToken += 1
    application.pausePlayback()
    application.closeWebSocket()
    application.releaseBitmaps()
    if (runtime.frameExtractor) runtime.frameExtractor.dispose()
    window.removeEventListener(
      'dragover',
      application.onWindowDragOver,
    )
    window.removeEventListener(
      'dragleave',
      application.onWindowDragLeave,
    )
    window.removeEventListener('drop', application.onWindowDrop)
    if (videoUrl.value) URL.revokeObjectURL(videoUrl.value)
  })
}
