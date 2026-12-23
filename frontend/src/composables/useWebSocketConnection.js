/**
 * WebSocket connection lifecycle and paced frame pumping.
 */
import { encodePacket } from '../lib/protocol.js'

/**
 * Attach WebSocket connect, close and frame-pump methods.
 * @param {Record<string, any>} application Shared application object.
 * @returns {void}
 */
export function useWebSocketConnection(application) {
  const {
    phase,
    wsConnected,
    frameTimes,
    totalFrames,
    captureWidth,
    captureHeight,
    settings,
    runtime,
  } = application

  application.closeWebSocket = function closeWebSocket() {
    runtime.socketGeneration += 1
    wsConnected.value = false
    const socket = runtime.socket
    runtime.socket = null
    if (!socket) return
    socket.onopen = null
    socket.onmessage = null
    socket.onerror = null
    socket.onclose = null
    try {
      socket.close()
    } catch (error) {
      // Ignore close errors on already-closed sockets.
    }
  }

  application.connectWebSocket = function connectWebSocket() {
    return new Promise((resolve, reject) => {
      const generation = ++runtime.socketGeneration
      if (runtime.socket) {
        runtime.socket.onclose = null
        try {
          runtime.socket.close()
        } catch (error) {
          // Ignore close errors on already-closed sockets.
        }
        runtime.socket = null
      }
      wsConnected.value = false
      const protocol =
        window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      const socket = new WebSocket(
        `${protocol}//${window.location.host}/ws`,
      )
      socket.binaryType = 'arraybuffer'
      runtime.socket = socket
      let settled = false
      const finishConnection = (error) => {
        if (settled) return
        settled = true
        if (error) reject(error)
        else resolve()
      }
      socket.onopen = () => {
        if (generation !== runtime.socketGeneration) return
        wsConnected.value = true
        application.log('WebSocket 已连接')
        finishConnection()
      }
      socket.onmessage = (event) => {
        if (generation !== runtime.socketGeneration) return
        application.handleWsMessage(event).catch((error) => {
          application.log(
            `消息处理失败：${error.message || error}`,
            'error',
          )
        })
      }
      socket.onerror = () => {
        if (generation !== runtime.socketGeneration) return
        application.log('WebSocket 连接异常', 'error')
      }
      socket.onclose = (event) => {
        if (generation !== runtime.socketGeneration) return
        wsConnected.value = false
        const reasonSuffix = event.reason
          ? `（${event.reason}）`
          : ''
        application.log(
          `WebSocket 已断开${reasonSuffix}`,
          'warn',
        )
        finishConnection(new Error('WebSocket 连接已关闭'))
      }
      setTimeout(() => {
        if (
          !settled &&
          generation === runtime.socketGeneration
        ) {
          finishConnection(new Error('WebSocket 连接超时'))
        }
      }, 10000)
    })
  }

  application.maybeFinishStream = function maybeFinishStream() {
    if (phase.value !== 'running' || runtime.endStreamSent) return
    const socket = runtime.socket
    if (!socket || socket.readyState !== WebSocket.OPEN) return
    const frameCount = frameTimes.value.length
    if (!frameCount || runtime.nextSendIndex < frameCount) return
    for (let index = 0; index < frameCount; index += 1) {
      if (!runtime.masks.has(index)) return
    }
    socket.send(JSON.stringify({ type: 'end_stream' }))
    runtime.endStreamSent = true
  }

  application.startPump = function startPump() {
    if (runtime.pumpRunning) return
    runtime.pumpRunning = true
    const currentPump = application.pumpFrames()
      .catch((error) => {
        application.log(
          `发送帧失败：${error.message || error}`,
          'error',
        )
      })
      .finally(() => {
        if (runtime.pumpPromise === currentPump) {
          runtime.pumpRunning = false
          runtime.pumpPromise = null
        }
      })
    runtime.pumpPromise = currentPump
  }

  application.pumpFrames = async function pumpFrames() {
    const token = runtime.sessionToken
    try {
      while (true) {
        if (token !== runtime.sessionToken) break
        const socket = runtime.socket
        if (!socket || socket.readyState !== WebSocket.OPEN) break
        if (!['editing', 'running'].includes(phase.value)) break
        const maximumIndex = Math.min(
          totalFrames.value - 1,
          runtime.highestReturned + settings.lead,
        )
        if (runtime.nextSendIndex > maximumIndex) break
        const frameIndex = runtime.nextSendIndex
        const frameTime = frameTimes.value[frameIndex]
        if (frameTime === undefined) break
        const width = captureWidth.value
        const height = captureHeight.value
        const blob = await runtime.frameExtractor.capture(
          frameTime,
          width,
          height,
        )
        if (token !== runtime.sessionToken) break
        if (!socket || socket.readyState !== WebSocket.OPEN) break
        const payload = await blob.arrayBuffer()
        if (token !== runtime.sessionToken) break
        socket.send(
          encodePacket(
            { type: 'frame', index: frameIndex, width, height },
            payload,
          ),
        )
        runtime.nextSendIndex = Math.max(
          runtime.nextSendIndex,
          frameIndex + 1,
        )
      }
    } finally {
      application.maybeFinishStream()
    }
  }
}
