/**
 * Small pure helpers for frame scheduling, seeking and time formatting.
 */

/**
 * Clamp a number into the inclusive [minimum, maximum] range.
 * @param {number} value Raw value.
 * @param {number} minimum Minimum allowed value.
 * @param {number} maximum Maximum allowed value.
 * @returns {number} Clamped value.
 */
export function clampValue(value, minimum, maximum) {
  return Math.min(maximum, Math.max(minimum, value))
}

/**
 * Format a time in seconds as `mm:ss.t`.
 * @param {number} seconds Time value in seconds.
 * @returns {string} Formatted time label.
 */
export function formatTime(seconds) {
  const safeValue = Math.max(0, Number(seconds) || 0)
  const minutes = Math.floor(safeValue / 60)
  const remainingSeconds = Math.floor(safeValue % 60)
  const tenths = Math.floor((safeValue - Math.floor(safeValue)) * 10)
  return `${String(minutes).padStart(2, '0')}:${String(remainingSeconds).padStart(2, '0')}.${tenths}`
}

/**
 * Build frame sample timestamps from 0 up to the video duration.
 * @param {number} durationSeconds Video duration in seconds.
 * @param {number} framesPerSecond Capture frame rate.
 * @returns {number[]} Frame timestamps in seconds.
 */
export function buildFrameSchedule(durationSeconds, framesPerSecond) {
  const timestamps = [0]
  const step = 1 / Math.max(1, framesPerSecond)
  let currentTime = step
  while (currentTime < durationSeconds - 1e-6) {
    timestamps.push(Number(currentTime.toFixed(6)))
    currentTime += step
  }
  return timestamps
}

/**
 * Find the nearest frame index at or before a media time.
 * @param {number[]} timestamps Sorted frame timestamps.
 * @param {number} mediaTime Current media time in seconds.
 * @returns {number} Matching frame index.
 */
export function findIndexForTime(timestamps, mediaTime) {
  if (!timestamps.length) return 0
  let lower = 0
  let upper = timestamps.length - 1
  let answer = 0
  while (lower <= upper) {
    const middle = Math.floor((lower + upper) / 2)
    if (timestamps[middle] <= mediaTime + 1e-4) {
      answer = middle
      lower = middle + 1
    } else {
      upper = middle - 1
    }
  }
  return answer
}
