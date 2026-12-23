/**
 * Handlers for JSON control messages and binary mask packets from the server.
 */
import { decodePacket } from '../lib/protocol.js'

/**
 * Attach server message handling methods.
 * @param {Record<string, any>} application Shared application object.
 * @returns {void}
 */
export function useServerMessages(application) {
  const {
    phase,
    warmingText,
    totalFrames,
    receivedCount,
    currentIndex,
    runtime,
  } = application

  application.handleFirstMask =
    async function handleFirstMask(header, payload) {
      const blob = new Blob([payload], { type: 'image/png' })
      runtime.firstPredictedBlob = blob
      runtime.masks.set(0, blob)
      application.clearCacheEntry(0)
      receivedCount.value = runtime.masks.size
      phase.value = 'editing'
      runtime.highestReturned = 0
      application.log(
        '收到 SAM3 首帧预测掩码，可擦除或添加',
        'ok',
      )
      await application.blobToMaskCanvas(blob)
      if (phase.value === 'editing') {
        application.renderMaskEditingOverlay()
        application.displayFrame(0, { seek: false })
      }
      application.startPump()
    }

  application.handleMaskPacket =
    function handleMaskPacket(header, payload) {
      const frameIndex = Number(header.frame)
      if (!Number.isFinite(frameIndex)) return
      const blob = new Blob([payload], { type: 'image/png' })
      runtime.masks.set(frameIndex, blob)
      application.clearCacheEntry(frameIndex)
      receivedCount.value = runtime.masks.size
      if (frameIndex > runtime.highestReturned) {
        runtime.highestReturned = frameIndex
      }
      if (
        frameIndex === totalFrames.value - 1 ||
        frameIndex % 10 === 0
      ) {
        application.log(
          `已收到第 ${frameIndex} 帧掩码`,
          'info',
        )
      }
      if (phase.value === 'running') {
        application.displayFrame(frameIndex, { seek: true })
      }
      application.startPump()
      application.maybeFinishStream()
    }

  application.handleTextMessage =
    function handleTextMessage(message) {
      if (!message || typeof message !== 'object') return
      if (message.type === 'session_ready') {
        application.log('后端会话已就绪', 'ok')
        return
      }
      if (message.type === 'status') {
        if (message.message) application.log(message.message)
        if (message.stage === 'warming_model') {
          warmingText.value =
            message.message || '正在预热模型…'
        } else if (message.stage === 'segmenting') {
          warmingText.value = '正在使用 SAM3 分割首帧…'
        }
        return
      }
      if (message.type === 'warmup_complete') {
        application.log(
          `模型预热完成：${message.label || message.model}`,
          'ok',
        )
        warmingText.value = '模型预热完成，正在使用 SAM3 分割首帧…'
        return
      }
      if (message.type === 'done') {
        application.log(
          `推理完成，共 ${message.total_frames ?? totalFrames.value} 帧`,
          'ok',
        )
        phase.value = 'done'
        if (totalFrames.value > 0) {
          application.displayFrame(currentIndex.value, {
            seek: false,
          })
        }
        return
      }
      if (message.type === 'error') {
        application.log(`错误：${message.message}`, 'error')
        if (
          ['preparing', 'warming', 'running'].includes(
            phase.value,
          )
        ) {
          phase.value = 'error'
        }
        return
      }
      if (message.type === 'pong') return
    }

  application.handleWsMessage = async function handleWsMessage(event) {
    if (typeof event.data === 'string') {
      try {
        application.handleTextMessage(JSON.parse(event.data))
      } catch (error) {
        application.log(
          `无法解析服务端消息：${error.message || error}`,
          'warn',
        )
      }
      return
    }
    const { header, payload } = decodePacket(event.data)
    if (header.type === 'first_mask') {
      await application.handleFirstMask(header, payload)
    } else if (header.type === 'mask') {
      application.handleMaskPacket(header, payload)
    }
  }
}
