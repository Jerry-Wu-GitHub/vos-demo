/**
 * Frontend helpers for the binary WebSocket packet format.
 */
const textEncoder = new TextEncoder()
const textDecoder = new TextDecoder()

/**
 * Encode a JSON header and binary payload into one packet buffer.
 * @param {Record<string, any>} header JSON message header.
 * @param {ArrayBuffer | Uint8Array} payload Binary payload.
 * @returns {ArrayBuffer} Encoded packet buffer.
 */
export function encodePacket(header, payload = new ArrayBuffer(0)) {
  const headerBytes = textEncoder.encode(JSON.stringify(header))
  const payloadBytes = payload instanceof Uint8Array
    ? payload
    : new Uint8Array(payload)
  const packet = new Uint8Array(
    4 + headerBytes.length + payloadBytes.length,
  )
  new DataView(packet.buffer).setUint32(0, headerBytes.length, false)
  packet.set(headerBytes, 4)
  packet.set(payloadBytes, 4 + headerBytes.length)
  return packet.buffer
}

/**
 * Decode a packet buffer into its JSON header and binary payload.
 * @param {ArrayBuffer} packetBuffer Packet buffer received from the server.
 * @returns {{header: Record<string, any>, payload: Uint8Array}} Decoded packet.
 */
export function decodePacket(packetBuffer) {
  const view = new DataView(packetBuffer)
  if (packetBuffer.byteLength < 4) {
    throw new Error('packet too short')
  }
  const headerLength = view.getUint32(0, false)
  const header = JSON.parse(
    textDecoder.decode(new Uint8Array(packetBuffer, 4, headerLength)),
  )
  const payload = new Uint8Array(packetBuffer, 4 + headerLength)
  return { header, payload }
}

/**
 * Convert a blob to base64 without the data URL prefix.
 * @param {Blob} blob Source blob.
 * @returns {Promise<string>} Base64 encoded content.
 */
export function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      const result = String(reader.result || '')
      const commaIndex = result.indexOf(',')
      resolve(commaIndex >= 0 ? result.slice(commaIndex + 1) : result)
    }
    reader.onerror = () => {
      reject(reader.error || new Error('base64 encode failed'))
    }
    reader.readAsDataURL(blob)
  })
}
