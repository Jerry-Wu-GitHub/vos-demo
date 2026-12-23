/**
 * Application of transport settings changes to the active session.
 */

/**
 * Attach the settings apply method.
 * @param {Record<string, any>} application Shared application object.
 * @returns {void}
 */
export function useSettingsApplication(application) {
  const {
    settings,
    showSettings,
    phase,
    videoFile,
    frameTimes,
    runtime,
  } = application

  application.applySettings = async function applySettings(
    nextSettings,
  ) {
    const activePhases = ['ready', 'warming', 'editing', 'running']
    const isActive = activePhases.includes(phase.value)
    if (videoFile.value && isActive) {
      await application.waitPumpIdle()
    }
    const previousSettings = {
      fps: settings.fps,
      resolution: settings.resolution,
      lead: settings.lead,
    }
    const fpsChanged =
      nextSettings.fps !== previousSettings.fps
    const resolutionChanged =
      nextSettings.resolution !== previousSettings.resolution
    const leadChanged =
      nextSettings.lead !== previousSettings.lead
    settings.fps = nextSettings.fps
    settings.resolution = nextSettings.resolution
    settings.lead = nextSettings.lead
    showSettings.value = false
    application.log(
      `设置已更新：${settings.fps} fps · ${settings.resolution}P · 领先 ${settings.lead} 帧`,
    )
    if (!videoFile.value) return
    if (phase.value === 'done') {
      application.log(
        '当前会话已完成的帧保持不变，不会重新推理',
        'info',
      )
      return
    }
    if (!isActive) return
    application.computeCaptureSize()
    if (fpsChanged) {
      application.updateScheduleForFps()
      application.log(
        `帧率已切换为 ${settings.fps} fps，已发送/推理过的帧保持不变`,
        'info',
      )
    }
    if (resolutionChanged && phase.value === 'ready') {
      await application.resendFirstFrameForResolution()
    }
    if (
      phase.value === 'editing' ||
      phase.value === 'running'
    ) {
      if (
        runtime.endStreamSent &&
        runtime.nextSendIndex < frameTimes.value.length
      ) {
        if (
          runtime.socket &&
          runtime.socket.readyState === WebSocket.OPEN
        ) {
          runtime.socket.send(
            JSON.stringify({ type: 'reopen_stream' }),
          )
        }
        runtime.endStreamSent = false
      }
      if (leadChanged || fpsChanged || resolutionChanged) {
        application.startPump()
        application.maybeFinishStream()
      }
    } else if (phase.value === 'ready') {
      application.renderReadyOverlay()
    }
  }
}
