/**
 * WebM duration metadata rebuilding used after MediaRecorder exports.
 */
import {
  ELEMENT_CLUSTER,
  ELEMENT_CUES,
  ELEMENT_CUE_CLUSTER_POSITION,
  ELEMENT_CUE_POINT,
  ELEMENT_CUE_TIME,
  ELEMENT_CUE_TRACK,
  ELEMENT_CUE_TRACK_POSITIONS,
  ELEMENT_DURATION,
  ELEMENT_INFO,
  ELEMENT_SEEK,
  ELEMENT_SEEK_HEAD,
  ELEMENT_SEEK_ID,
  ELEMENT_SEEK_POSITION,
  ELEMENT_SEGMENT,
  ELEMENT_TRACKS,
} from './constants.js'
import {
  buildElement,
  buildFloat64Element,
  buildUnsignedElement,
  concatenateBytes,
  encodeElementId,
  encodeElementSize,
} from './ebml.js'
import { parseWebm } from './parser.js'

/**
 * Build a SeekHead element for the rebuilt segment.
 * @param {number} infoPosition Byte offset of Info.
 * @param {number} tracksPosition Byte offset of Tracks.
 * @param {number} cuesPosition Byte offset of Cues.
 * @returns {Uint8Array} Serialized SeekHead element.
 */
export function buildSeekHead(infoPosition, tracksPosition, cuesPosition) {
  const entries = [
    [ELEMENT_INFO, infoPosition],
    [ELEMENT_TRACKS, tracksPosition],
    [ELEMENT_CUES, cuesPosition],
  ]
  const seekEntries = entries.map(([elementId, position]) => buildElement(
    ELEMENT_SEEK,
    concatenateBytes([
      buildElement(ELEMENT_SEEK_ID, encodeElementId(elementId)),
      buildUnsignedElement(ELEMENT_SEEK_POSITION, position, 8),
    ]),
  ))
  return buildElement(ELEMENT_SEEK_HEAD, concatenateBytes(seekEntries))
}

/**
 * Build a Cues element for fast seeking to clusters.
 * @param {Array<{timecode: number, offset: number}>} clusters Parsed clusters.
 * @param {number} trackNumber Video track number.
 * @returns {Uint8Array} Serialized Cues element.
 */
export function buildCues(clusters, trackNumber) {
  const cuePoints = clusters.map((cluster) => buildElement(
    ELEMENT_CUE_POINT,
    concatenateBytes([
      buildUnsignedElement(ELEMENT_CUE_TIME, cluster.timecode),
      buildElement(
        ELEMENT_CUE_TRACK_POSITIONS,
        concatenateBytes([
          buildUnsignedElement(ELEMENT_CUE_TRACK, trackNumber),
          buildUnsignedElement(
            ELEMENT_CUE_CLUSTER_POSITION,
            cluster.offset,
          ),
        ]),
      ),
    ]),
  ))
  return buildElement(ELEMENT_CUES, concatenateBytes(cuePoints))
}

/**
 * Rebuild a WebM byte stream with an explicit duration and seek metadata.
 * @param {Uint8Array} bytes Original WebM bytes.
 * @param {number} durationMs Duration in milliseconds.
 * @returns {Uint8Array} Rebuilt WebM bytes.
 */
export function rebuildWebm(bytes, durationMs) {
  const parsed = parseWebm(bytes)
  const infoEntries = parsed.info.kept.slice()
  const durationUnits = (
    Math.max(1, durationMs) * 1000000
  ) / parsed.info.timeScale
  infoEntries.push(buildFloat64Element(ELEMENT_DURATION, durationUnits))
  const infoElement = buildElement(
    ELEMENT_INFO,
    concatenateBytes(infoEntries),
  )
  const tracksElement = buildElement(
    ELEMENT_TRACKS,
    parsed.tracksPayload,
  )

  const seekHeadSize = buildSeekHead(0, 0, 0).length
  const infoPosition = seekHeadSize
  const tracksPosition = infoPosition + infoElement.length
  let cursor = tracksPosition + tracksElement.length

  for (const cluster of parsed.clusters) {
    cluster.offset = cursor
    cluster.size = buildElement(ELEMENT_CLUSTER, cluster.payload).length
    cursor += cluster.size
  }
  const cuesPosition = cursor
  const cuesElement = buildCues(parsed.clusters, parsed.trackNumber)
  const seekHead = buildSeekHead(
    infoPosition,
    tracksPosition,
    cuesPosition,
  )

  const clusterElements = parsed.clusters.map(
    (cluster) => buildElement(ELEMENT_CLUSTER, cluster.payload),
  )
  const segmentPayload = concatenateBytes([
    seekHead,
    infoElement,
    tracksElement,
    ...clusterElements,
    cuesElement,
  ])
  const segment = concatenateBytes([
    encodeElementId(ELEMENT_SEGMENT),
    encodeElementSize(segmentPayload.length),
    segmentPayload,
  ])
  return concatenateBytes([parsed.prefix, segment])
}

/**
 * Fix a WebM blob duration, returning the original blob on failure.
 * @param {Blob} blob Recorded WebM blob.
 * @param {number} durationMs Recording duration in milliseconds.
 * @returns {Promise<Blob>} Blob with repaired duration when possible.
 */
export async function fixWebmDuration(blob, durationMs) {
  try {
    const bytes = new Uint8Array(await blob.arrayBuffer())
    const fixedBytes = rebuildWebm(bytes, durationMs)
    return new Blob([fixedBytes], { type: 'video/webm' })
  } catch (error) {
    return blob
  }
}
