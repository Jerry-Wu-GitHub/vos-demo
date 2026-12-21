const encoder = new TextEncoder()
const decoder = new TextDecoder()

export function encodePacket(header, payload = new ArrayBuffer(0)) {
  const headerBytes = encoder.encode(JSON.stringify(header))
  const payloadBytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload)
  const out = new Uint8Array(4 + headerBytes.length + payloadBytes.length)
  new DataView(out.buffer).setUint32(0, headerBytes.length, false)
  out.set(headerBytes, 4)
  out.set(payloadBytes, 4 + headerBytes.length)
  return out.buffer
}

export function decodePacket(buffer) {
  const view = new DataView(buffer)
  if (buffer.byteLength < 4) throw new Error('packet too short')
  const length = view.getUint32(0, false)
  const header = JSON.parse(decoder.decode(new Uint8Array(buffer, 4, length)))
  const payload = new Uint8Array(buffer, 4 + length)
  return { header, payload }
}

export function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      const result = String(reader.result || '')
      const index = result.indexOf(',')
      resolve(index >= 0 ? result.slice(index + 1) : result)
    }
    reader.onerror = () => reject(reader.error || new Error('base64 encode failed'))
    reader.readAsDataURL(blob)
  })
}
