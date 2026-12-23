import JSZip from 'jszip'
import { deflate } from 'pako'

const PNG_SIGNATURE = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10])
const PREVIEW_PALETTE = [
  [77, 208, 225],
  [255, 92, 122],
  [124, 255, 155],
  [255, 183, 77],
  [198, 120, 221],
  [97, 175, 239],
]

let crcTable = null
let paletteCache = null

function getCrcTable() {
  if (crcTable) return crcTable
  crcTable = new Uint32Array(256)
  for (let n = 0; n < 256; n += 1) {
    let c = n
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1)
    }
    crcTable[n] = c >>> 0
  }
  return crcTable
}

function crc32(bytes) {
  const table = getCrcTable()
  let c = 0xffffffff
  for (let i = 0; i < bytes.length; i += 1) {
    c = table[(c ^ bytes[i]) & 0xff] ^ (c >>> 8)
  }
  return (c ^ 0xffffffff) >>> 0
}

function makeChunk(type, data) {
  const typeBytes = new TextEncoder().encode(type)
  const out = new Uint8Array(12 + data.length)
  const view = new DataView(out.buffer)
  view.setUint32(0, data.length, false)
  out.set(typeBytes, 4)
  out.set(data, 8)
  view.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)), false)
  return out
}

function hsvToRgb(h, s, v) {
  const c = v * s
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1))
  const m = v - c
  let r = 0
  let g = 0
  let b = 0
  if (h < 60) [r, g, b] = [c, x, 0]
  else if (h < 120) [r, g, b] = [x, c, 0]
  else if (h < 180) [r, g, b] = [0, c, x]
  else if (h < 240) [r, g, b] = [0, x, c]
  else if (h < 300) [r, g, b] = [x, 0, c]
  else [r, g, b] = [c, 0, x]
  return [
    Math.round((r + m) * 255),
    Math.round((g + m) * 255),
    Math.round((b + m) * 255),
  ]
}

export function makeMaskPalette() {
  if (paletteCache) return paletteCache
  const palette = new Uint8Array(768)
  for (let i = 1; i < 256; i += 1) {
    const [r, g, b] = hsvToRgb((i * 137.508) % 360, 0.68, 0.95)
    palette[i * 3] = r
    palette[i * 3 + 1] = g
    palette[i * 3 + 2] = b
  }
  paletteCache = palette
  return palette
}

export function sanitizeBaseName(name) {
  const raw = String(name || 'video').replace(/\.[^.]+$/, '').trim()
  const clean = raw.replace(/[\\/:*?"<>|\s]+/g, '_').replace(/^_+|_+$/g, '')
  return clean || 'video'
}

export function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(url), 30000)
}

function encodeIndexedPng(labels, width, height, palette) {
  const stride = width + 1
  const raw = new Uint8Array(stride * height)
  for (let y = 0; y < height; y += 1) {
    raw[y * stride] = 0
    raw.set(labels.subarray(y * width, (y + 1) * width), y * stride + 1)
  }
  const compressed = deflate(raw, { level: 6 })
  const ihdr = new Uint8Array(13)
  const view = new DataView(ihdr.buffer)
  view.setUint32(0, width, false)
  view.setUint32(4, height, false)
  ihdr[8] = 8
  ihdr[9] = 3
  ihdr[10] = 0
  ihdr[11] = 0
  ihdr[12] = 0
  const chunks = [
    PNG_SIGNATURE,
    makeChunk('IHDR', ihdr),
    makeChunk('PLTE', palette),
    makeChunk('IDAT', compressed),
    makeChunk('IEND', new Uint8Array(0)),
  ]
  const total = chunks.reduce((sum, chunk) => sum + chunk.length, 0)
  const png = new Uint8Array(total)
  let offset = 0
  for (const chunk of chunks) {
    png.set(chunk, offset)
    offset += chunk.length
  }
  return png
}

function resizeLabelsNearest(labels, srcWidth, srcHeight, dstWidth, dstHeight) {
  if (srcWidth === dstWidth && srcHeight === dstHeight) return labels
  const out = new Uint8Array(dstWidth * dstHeight)
  const xmap = new Uint32Array(dstWidth)
  for (let x = 0; x < dstWidth; x += 1) {
    xmap[x] = Math.min(srcWidth - 1, Math.floor((x * srcWidth) / dstWidth))
  }
  for (let y = 0; y < dstHeight; y += 1) {
    const sy = Math.min(srcHeight - 1, Math.floor((y * srcHeight) / dstHeight))
    const srcRow = sy * srcWidth
    const dstRow = y * dstWidth
    for (let x = 0; x < dstWidth; x += 1) {
      out[dstRow + x] = labels[srcRow + xmap[x]]
    }
  }
  return out
}

async function maskBlobToLabels(blob) {
  const bitmap = await createImageBitmap(blob)
  try {
    const width = bitmap.width
    const height = bitmap.height
    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    ctx.drawImage(bitmap, 0, 0)
    const data = ctx.getImageData(0, 0, width, height).data
    const labels = new Uint8Array(width * height)
    for (let p = 0, q = 0; p < data.length; p += 4, q += 1) {
      const value = data[p]
      labels[q] = value === 255 ? 1 : value
    }
    return { labels, width, height }
  } finally {
    if (bitmap.close) bitmap.close()
  }
}

export async function buildMasksZip({
  masks,
  totalFrames,
  videoName,
  originalWidth,
  originalHeight,
  onProgress,
}) {
  if (!masks || !totalFrames || !originalWidth || !originalHeight) {
    throw new Error('没有可导出的掩码')
  }
  const palette = makeMaskPalette()
  const zip = new JSZip()
  const videoId = sanitizeBaseName(videoName)
  const folder = zip.folder(videoId)
  for (let index = 0; index < totalFrames; index += 1) {
    const blob = masks.get(index)
    if (!blob) throw new Error(`缺少第 ${index} 帧掩码`)
    const { labels, width, height } = await maskBlobToLabels(blob)
    const scaled = resizeLabelsNearest(labels, width, height, originalWidth, originalHeight)
    const png = encodeIndexedPng(scaled, originalWidth, originalHeight, palette)
    folder.file(`${String(index).padStart(5, '0')}.png`, png)
    if (onProgress) onProgress(index + 1, totalFrames)
    if (index % 4 === 0) {
      await new Promise((resolve) => setTimeout(resolve, 0))
    }
  }
  return await zip.generateAsync({
    type: 'blob',
    compression: 'DEFLATE',
    compressionOptions: { level: 6 },
  })
}

export function colorizeMaskBitmap(bitmap) {
  const width = bitmap.width
  const height = bitmap.height
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  ctx.drawImage(bitmap, 0, 0)
  const image = ctx.getImageData(0, 0, width, height)
  const data = image.data
  for (let p = 0; p < data.length; p += 4) {
    const value = data[p]
    if (value > 0) {
      const id = value === 255 ? 1 : value
      const color = PREVIEW_PALETTE[(id - 1) % PREVIEW_PALETTE.length]
      data[p] = color[0]
      data[p + 1] = color[1]
      data[p + 2] = color[2]
      data[p + 3] = 125
    } else {
      data[p] = 0
      data[p + 1] = 0
      data[p + 2] = 0
      data[p + 3] = 0
    }
  }
  ctx.putImageData(image, 0, 0)
  return canvas
}

export function computeEvenExportSize(originalWidth, originalHeight, shortSide) {
  const side = Math.min(originalWidth, originalHeight)
  const scale = Math.min(1, shortSide / Math.max(1, side))
  let width = Math.max(2, Math.round(originalWidth * scale))
  let height = Math.max(2, Math.round(originalHeight * scale))
  if (width % 2 !== 0) width += 1
  if (height % 2 !== 0) height += 1
  return { width, height }
}

export function pickRecordingMime() {
  if (typeof window === 'undefined' || !window.MediaRecorder) return ''
  const candidates = [
    'video/webm;codecs=vp9',
    'video/webm;codecs=vp8',
    'video/webm',
    'video/mp4;codecs=avc1.42E01E',
    'video/mp4',
  ]
  for (const mime of candidates) {
    try {
      if (window.MediaRecorder.isTypeSupported(mime)) return mime
    } catch (error) {
      // ignore
    }
  }
  return ''
}
