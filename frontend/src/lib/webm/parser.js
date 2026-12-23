/**
 * WebM/EBML parsing helpers used before rebuilding duration metadata.
 */
import {
  DEFAULT_TIMECODE_SCALE,
  ELEMENT_CLUSTER,
  ELEMENT_CUES,
  ELEMENT_DURATION,
  ELEMENT_INFO,
  ELEMENT_SEEK_HEAD,
  ELEMENT_SEGMENT,
  ELEMENT_TIMECODE,
  ELEMENT_TIMECODE_SCALE,
  ELEMENT_TRACK_ENTRY,
  ELEMENT_TRACK_NUMBER,
  ELEMENT_TRACK_TYPE,
  ELEMENT_TRACKS,
} from './constants.js'
import {
  buildUnsignedElement,
  readElementHeader,
  readUnsignedInteger,
} from './ebml.js'

/**
 * Find the end offset of a cluster with unknown size.
 * @param {Uint8Array} bytes Source bytes.
 * @param {number} start Cluster payload start offset.
 * @param {number} limit Maximum allowed offset.
 * @returns {number} Detected cluster end offset.
 */
export function findUnknownClusterEnd(bytes, start, limit) {
  let position = start
  while (position < limit) {
    const header = readElementHeader(bytes, position)
    if (
      header.id === ELEMENT_CLUSTER ||
      header.id === ELEMENT_CUES ||
      header.id === ELEMENT_SEEK_HEAD
    ) {
      return position
    }
    if (header.size === null) return limit
    const endPosition = header.dataStart + header.size
    if (endPosition > limit) return limit
    position = endPosition
  }
  return limit
}

/**
 * Parse the Info element, dropping old duration and keeping other entries.
 * @param {Uint8Array} payload Info element payload.
 * @returns {{kept: Uint8Array[], timeScale: number}} Parsed info metadata.
 */
export function parseInfoPayload(payload) {
  let timeScale = DEFAULT_TIMECODE_SCALE
  let hasTimeScale = false
  const kept = []
  let position = 0
  while (position < payload.length) {
    const header = readElementHeader(payload, position)
    if (header.size === null) break
    const endPosition = header.dataStart + header.size
    if (endPosition > payload.length) break
    const elementBytes = payload.subarray(position, endPosition)
    if (header.id === ELEMENT_DURATION) {
      position = endPosition
      continue
    }
    if (header.id === ELEMENT_TIMECODE_SCALE) {
      const parsedScale = readUnsignedInteger(
        payload,
        header.dataStart,
        endPosition,
      )
      if (parsedScale > 0) {
        timeScale = parsedScale
        hasTimeScale = true
      }
    }
    kept.push(elementBytes)
    position = endPosition
  }
  if (!hasTimeScale) {
    kept.unshift(
      buildUnsignedElement(ELEMENT_TIMECODE_SCALE, DEFAULT_TIMECODE_SCALE),
    )
  }
  return { kept, timeScale }
}

/**
 * Find the first video track number in a Tracks payload.
 * @param {Uint8Array} payload Tracks element payload.
 * @returns {number} Video track number, defaulting to 1.
 */
export function parseVideoTrackNumber(payload) {
  let position = 0
  while (position < payload.length) {
    const header = readElementHeader(payload, position)
    if (header.size === null) break
    const endPosition = header.dataStart + header.size
    if (endPosition > payload.length) break
    if (header.id === ELEMENT_TRACK_ENTRY) {
      let trackType = 0
      let trackNumber = null
      let innerPosition = header.dataStart
      while (innerPosition < endPosition) {
        const child = readElementHeader(payload, innerPosition)
        if (child.size === null) break
        const childEnd = child.dataStart + child.size
        if (childEnd > endPosition) break
        if (child.id === ELEMENT_TRACK_TYPE) {
          trackType = readUnsignedInteger(
            payload,
            child.dataStart,
            childEnd,
          )
        } else if (child.id === ELEMENT_TRACK_NUMBER) {
          trackNumber = readUnsignedInteger(
            payload,
            child.dataStart,
            childEnd,
          )
        }
        innerPosition = childEnd
      }
      if (trackType === 1 && trackNumber) return trackNumber
    }
    position = endPosition
  }
  return 1
}

/**
 * Read the first timecode value from a cluster payload.
 * @param {Uint8Array} payload Cluster element payload.
 * @returns {number} Cluster timecode.
 */
export function parseClusterTimecode(payload) {
  let position = 0
  while (position < payload.length) {
    const header = readElementHeader(payload, position)
    if (header.size === null) break
    const endPosition = header.dataStart + header.size
    if (endPosition > payload.length) break
    if (header.id === ELEMENT_TIMECODE) {
      return readUnsignedInteger(payload, header.dataStart, endPosition)
    }
    position = endPosition
  }
  return 0
}

/**
 * Parse the top-level WebM structure into prefix, info, tracks and clusters.
 * @param {Uint8Array} bytes Complete WebM bytes.
 * @returns {{prefix: Uint8Array, info: {kept: Uint8Array[], timeScale: number}, tracksPayload: Uint8Array, trackNumber: number, clusters: Array<{payload: Uint8Array, timecode: number, offset: number, size: number}>}} Parsed structure.
 */
export function parseWebm(bytes) {
  let position = 0
  let segmentStart = -1
  let segmentHeader = null
  while (position < bytes.length) {
    const header = readElementHeader(bytes, position)
    if (header.id === ELEMENT_SEGMENT) {
      segmentStart = position
      segmentHeader = header
      break
    }
    if (header.size === null) throw new Error('unsupported EBML layout')
    position = header.dataStart + header.size
  }
  if (!segmentHeader) throw new Error('missing WebM segment')
  const segmentStartOffset = segmentHeader.dataStart
  const segmentEnd = segmentHeader.size === null
    ? bytes.length
    : Math.min(bytes.length, segmentStartOffset + segmentHeader.size)

  let infoPayload = null
  let tracksPayload = null
  const clusters = []
  position = segmentStartOffset
  while (position < segmentEnd) {
    const header = readElementHeader(bytes, position)
    let dataEnd
    if (header.size === null) {
      if (header.id !== ELEMENT_CLUSTER) {
        throw new Error('unsupported unknown-size element')
      }
      dataEnd = findUnknownClusterEnd(
        bytes,
        header.dataStart,
        segmentEnd,
      )
    } else {
      dataEnd = header.dataStart + header.size
      if (dataEnd > segmentEnd) throw new Error('truncated WebM element')
    }
    if (header.id === ELEMENT_INFO) {
      infoPayload = bytes.subarray(header.dataStart, dataEnd)
    } else if (header.id === ELEMENT_TRACKS) {
      tracksPayload = bytes.subarray(header.dataStart, dataEnd)
    } else if (header.id === ELEMENT_CLUSTER) {
      const payload = bytes.subarray(header.dataStart, dataEnd)
      clusters.push({
        payload,
        timecode: parseClusterTimecode(payload),
        offset: 0,
        size: 0,
      })
    }
    position = dataEnd
  }
  if (!infoPayload) throw new Error('missing WebM info')
  const prefix = bytes.subarray(0, segmentStart)

  return {
    prefix,
    info: parseInfoPayload(infoPayload),
    tracksPayload: tracksPayload || new Uint8Array(0),
    trackNumber: tracksPayload ? parseVideoTrackNumber(tracksPayload) : 1,
    clusters,
  }
}
