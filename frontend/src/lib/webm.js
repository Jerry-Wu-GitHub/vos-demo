const ID_EBML = 0x1a45dfa3
const ID_SEGMENT = 0x18538067
const ID_SEEK_HEAD = 0x114d9b74
const ID_SEEK = 0x4dbb
const ID_SEEK_ID = 0x53ab
const ID_SEEK_POSITION = 0x53ac
const ID_INFO = 0x1549a966
const ID_TIMECODE_SCALE = 0x2ad7b1
const ID_DURATION = 0x4489
const ID_TRACKS = 0x1654ae6b
const ID_TRACK_ENTRY = 0xae
const ID_TRACK_NUMBER = 0xd7
const ID_TRACK_TYPE = 0x83
const ID_CLUSTER = 0x1f43b675
const ID_TIMECODE = 0xe7
const ID_CUES = 0x1c53bb6b
const ID_CUE_POINT = 0xbb
const ID_CUE_TIME = 0xb3
const ID_CUE_TRACK_POSITIONS = 0xb7
const ID_CUE_TRACK = 0xf7
const ID_CUE_CLUSTER_POSITION = 0xf1

function idToBytes(id) {
  if (id < 0x100) return Uint8Array.of(id)
  if (id < 0x10000) return Uint8Array.of(id >>> 8, id & 0xff)
  if (id < 0x1000000) return Uint8Array.of(id >>> 16, (id >>> 8) & 0xff, id & 0xff)
  return Uint8Array.of(id >>> 24, (id >>> 16) & 0xff, (id >>> 8) & 0xff, id & 0xff)
}

function readIdLength(first) {
  if (first & 0x80) return 1
  if (first & 0x40) return 2
  if (first & 0x20) return 3
  if (first & 0x10) return 4
  throw new Error('invalid EBML id')
}

function readId(bytes, pos) {
  const length = readIdLength(bytes[pos])
  let value = 0
  for (let i = 0; i < length; i += 1) {
    value = value * 256 + bytes[pos + i]
  }
  return { value, length }
}

function readSize(bytes, pos) {
  const first = bytes[pos]
  let length = 1
  let mask = 0x80
  while (length <= 8 && !(first & mask)) {
    mask >>= 1
    length += 1
  }
  if (length > 8) throw new Error('invalid EBML size')
  let value = first & (mask - 1)
  let unknown = (first & (mask - 1)) === (mask - 1)
  for (let i = 1; i < length; i += 1) {
    const byte = bytes[pos + i]
    if (byte !== 0xff) unknown = false
    value = value * 256 + byte
  }
  return { value: unknown ? null : value, length }
}

function readElementHeader(bytes, pos) {
  const id = readId(bytes, pos)
  const size = readSize(bytes, pos + id.length)
  return {
    id: id.value,
    idLength: id.length,
    size: size.value,
    length: id.length + size.length,
    dataStart: pos + id.length + size.length,
  }
}

function encodeSize(value) {
  for (let length = 1; length <= 8; length += 1) {
    const max = Math.pow(2, 7 * length) - 2
    if (value <= max) {
      const out = new Uint8Array(length)
      let rest = value
      for (let i = length - 1; i >= 0; i -= 1) {
        out[i] = rest % 256
        rest = Math.floor(rest / 256)
      }
      out[0] |= 0x80 >> (length - 1)
      return out
    }
  }
  throw new Error('EBML size too large')
}

function concatBytes(parts) {
  let total = 0
  for (const part of parts) total += part.length
  const out = new Uint8Array(total)
  let offset = 0
  for (const part of parts) {
    out.set(part, offset)
    offset += part.length
  }
  return out
}

function buildElement(id, payload) {
  const idBytes = idToBytes(id)
  const sizeBytes = encodeSize(payload.length)
  const out = new Uint8Array(idBytes.length + sizeBytes.length + payload.length)
  out.set(idBytes, 0)
  out.set(sizeBytes, idBytes.length)
  out.set(payload, idBytes.length + sizeBytes.length)
  return out
}

function uintBytes(value, fixedLength = 0) {
  let length = 1
  let temp = value
  while (temp >= 256) {
    temp = Math.floor(temp / 256)
    length += 1
  }
  if (fixedLength) length = fixedLength
  const out = new Uint8Array(length)
  let rest = value
  for (let i = length - 1; i >= 0; i -= 1) {
    out[i] = rest % 256
    rest = Math.floor(rest / 256)
  }
  return out
}

function buildUintElement(id, value, fixedLength = 0) {
  return buildElement(id, uintBytes(value, fixedLength))
}

function readUint(bytes, start, end) {
  let value = 0
  for (let i = start; i < end; i += 1) value = value * 256 + bytes[i]
  return value
}

function buildFloat64Element(id, value) {
  const payload = new Uint8Array(8)
  new DataView(payload.buffer).setFloat64(0, value, false)
  return buildElement(id, payload)
}

function findUnknownClusterEnd(bytes, start, limit) {
  let pos = start
  while (pos < limit) {
    const header = readElementHeader(bytes, pos)
    if (header.id === ID_CLUSTER || header.id === ID_CUES || header.id === ID_SEEK_HEAD) return pos
    if (header.size === null) return limit
    const end = header.dataStart + header.size
    if (end > limit) return limit
    pos = end
  }
  return limit
}

function parseInfo(payload) {
  let timeScale = 1000000
  let hasTimeScale = false
  const kept = []
  let pos = 0
  while (pos < payload.length) {
    const header = readElementHeader(payload, pos)
    if (header.size === null) break
    const end = header.dataStart + header.size
    if (end > payload.length) break
    const element = payload.subarray(pos, end)
    if (header.id === ID_DURATION) {
      pos = end
      continue
    }
    if (header.id === ID_TIMECODE_SCALE) {
      const scale = readUint(payload, header.dataStart, end)
      if (scale > 0) {
        timeScale = scale
        hasTimeScale = true
      }
    }
    kept.push(element)
    pos = end
  }
  if (!hasTimeScale) {
    kept.unshift(buildUintElement(ID_TIMECODE_SCALE, 1000000))
  }
  return { kept, timeScale }
}

function parseVideoTrackNumber(payload) {
  let pos = 0
  while (pos < payload.length) {
    const header = readElementHeader(payload, pos)
    if (header.size === null) break
    const end = header.dataStart + header.size
    if (end > payload.length) break
    if (header.id === ID_TRACK_ENTRY) {
      let type = 0
      let number = null
      let inner = header.dataStart
      while (inner < end) {
        const child = readElementHeader(payload, inner)
        if (child.size === null) break
        const childEnd = child.dataStart + child.size
        if (childEnd > end) break
        if (child.id === ID_TRACK_TYPE) {
          type = readUint(payload, child.dataStart, childEnd)
        } else if (child.id === ID_TRACK_NUMBER) {
          number = readUint(payload, child.dataStart, childEnd)
        }
        inner = childEnd
      }
      if (type === 1 && number) return number
    }
    pos = end
  }
  return 1
}

function parseClusterTimecode(payload) {
  let pos = 0
  while (pos < payload.length) {
    const header = readElementHeader(payload, pos)
    if (header.size === null) break
    const end = header.dataStart + header.size
    if (end > payload.length) break
    if (header.id === ID_TIMECODE) return readUint(payload, header.dataStart, end)
    pos = end
  }
  return 0
}

function parseWebm(bytes) {
  let pos = 0
  let segmentStart = -1
  let segmentHeader = null
  while (pos < bytes.length) {
    const header = readElementHeader(bytes, pos)
    if (header.id === ID_SEGMENT) {
      segmentStart = pos
      segmentHeader = header
      break
    }
    if (header.size === null) throw new Error('unsupported EBML layout')
    pos = header.dataStart + header.size
  }
  if (!segmentHeader) throw new Error('missing WebM segment')
  const segmentStartOffset = segmentHeader.dataStart
  const segmentEnd = segmentHeader.size === null
    ? bytes.length
    : Math.min(bytes.length, segmentStartOffset + segmentHeader.size)

  let infoPayload = null
  let tracksPayload = null
  const clusters = []
  pos = segmentStartOffset
  while (pos < segmentEnd) {
    const header = readElementHeader(bytes, pos)
    let dataEnd
    if (header.size === null) {
      if (header.id !== ID_CLUSTER) throw new Error('unsupported unknown-size element')
      dataEnd = findUnknownClusterEnd(bytes, header.dataStart, segmentEnd)
    } else {
      dataEnd = header.dataStart + header.size
      if (dataEnd > segmentEnd) throw new Error('truncated WebM element')
    }
    if (header.id === ID_INFO) {
      infoPayload = bytes.subarray(header.dataStart, dataEnd)
    } else if (header.id === ID_TRACKS) {
      tracksPayload = bytes.subarray(header.dataStart, dataEnd)
    } else if (header.id === ID_CLUSTER) {
      const payload = bytes.subarray(header.dataStart, dataEnd)
      clusters.push({ payload, timecode: parseClusterTimecode(payload), offset: 0, size: 0 })
    }
    pos = dataEnd
  }
  if (!infoPayload) throw new Error('missing WebM info')
  const prefix = bytes.subarray(0, segmentStart)

  return {
    prefix,
    info: parseInfo(infoPayload),
    tracksPayload: tracksPayload || new Uint8Array(0),
    trackNumber: tracksPayload ? parseVideoTrackNumber(tracksPayload) : 1,
    clusters,
  }
}

function buildSeekHead(infoPosition, tracksPosition, cuesPosition) {
  const entry = (id, position) => buildElement(
    ID_SEEK,
    concatBytes([
      buildElement(ID_SEEK_ID, idToBytes(id)),
      buildUintElement(ID_SEEK_POSITION, position, 8),
    ]),
  )
  return buildElement(
    ID_SEEK_HEAD,
    concatBytes([
      entry(ID_INFO, infoPosition),
      entry(ID_TRACKS, tracksPosition),
      entry(ID_CUES, cuesPosition),
    ]),
  )
}

function buildCues(clusters, trackNumber) {
  const points = clusters.map((cluster) => buildElement(
    ID_CUE_POINT,
    concatBytes([
      buildUintElement(ID_CUE_TIME, cluster.timecode),
      buildElement(
        ID_CUE_TRACK_POSITIONS,
        concatBytes([
          buildUintElement(ID_CUE_TRACK, trackNumber),
          buildUintElement(ID_CUE_CLUSTER_POSITION, cluster.offset),
        ]),
      ),
    ]),
  ))
  return buildElement(ID_CUES, concatBytes(points))
}

export function rebuildWebm(bytes, durationMs) {
  const parsed = parseWebm(bytes)
  const infoEntries = parsed.info.kept.slice()
  const durationUnits = (Math.max(1, durationMs) * 1000000) / parsed.info.timeScale
  infoEntries.push(buildFloat64Element(ID_DURATION, durationUnits))
  const infoElement = buildElement(ID_INFO, concatBytes(infoEntries))
  const tracksElement = buildElement(ID_TRACKS, parsed.tracksPayload)

  const seekHeadSize = buildSeekHead(0, 0, 0).length
  const infoPosition = seekHeadSize
  const tracksPosition = infoPosition + infoElement.length
  let cursor = tracksPosition + tracksElement.length

  for (const cluster of parsed.clusters) {
    cluster.offset = cursor
    cluster.size = buildElement(ID_CLUSTER, cluster.payload).length
    cursor += cluster.size
  }
  const cuesPosition = cursor
  const cuesElement = buildCues(parsed.clusters, parsed.trackNumber)
  const seekHead = buildSeekHead(infoPosition, tracksPosition, cuesPosition)

  const segmentPayload = concatBytes([
    seekHead,
    infoElement,
    tracksElement,
    ...parsed.clusters.map((cluster) => buildElement(ID_CLUSTER, cluster.payload)),
    cuesElement,
  ])
  const segment = concatBytes([
    idToBytes(ID_SEGMENT),
    encodeSize(segmentPayload.length),
    segmentPayload,
  ])
  return concatBytes([parsed.prefix, segment])
}

export async function fixWebmDuration(blob, durationMs) {
  try {
    const bytes = new Uint8Array(await blob.arrayBuffer())
    const fixed = rebuildWebm(bytes, durationMs)
    return new Blob([fixed], { type: 'video/webm' })
  } catch (error) {
    return blob
  }
}
