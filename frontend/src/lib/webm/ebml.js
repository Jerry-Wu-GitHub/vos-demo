/**
 * Low-level EBML encoding and decoding helpers for WebM rebuilding.
 */

/**
 * Encode an EBML element ID as big-endian bytes.
 * @param {number} elementId Numeric element ID.
 * @returns {Uint8Array} Encoded ID bytes.
 */
export function encodeElementId(elementId) {
  if (elementId < 0x100) return Uint8Array.of(elementId)
  if (elementId < 0x10000) {
    return Uint8Array.of(elementId >>> 8, elementId & 0xff)
  }
  if (elementId < 0x1000000) {
    return Uint8Array.of(
      elementId >>> 16,
      (elementId >>> 8) & 0xff,
      elementId & 0xff,
    )
  }
  return Uint8Array.of(
    elementId >>> 24,
    (elementId >>> 16) & 0xff,
    (elementId >>> 8) & 0xff,
    elementId & 0xff,
  )
}

/**
 * Determine the byte length of an EBML ID from its first byte.
 * @param {number} firstByte First byte of the element ID.
 * @returns {number} ID length in bytes.
 */
export function readElementIdLength(firstByte) {
  if (firstByte & 0x80) return 1
  if (firstByte & 0x40) return 2
  if (firstByte & 0x20) return 3
  if (firstByte & 0x10) return 4
  throw new Error('invalid EBML id')
}

/**
 * Read an EBML ID at the given byte position.
 * @param {Uint8Array} bytes Source byte buffer.
 * @param {number} position Offset to read from.
 * @returns {{value: number, length: number}} Element ID and byte length.
 */
export function readElementId(bytes, position) {
  const length = readElementIdLength(bytes[position])
  let value = 0
  for (let index = 0; index < length; index += 1) {
    value = value * 256 + bytes[position + index]
  }
  return { value, length }
}

/**
 * Read an EBML variable-length size field.
 * @param {Uint8Array} bytes Source byte buffer.
 * @param {number} position Offset to read from.
 * @returns {{value: number | null, length: number}} Size value and byte length.
 */
export function readElementSize(bytes, position) {
  const firstByte = bytes[position]
  let length = 1
  let mask = 0x80
  while (length <= 8 && !(firstByte & mask)) {
    mask >>= 1
    length += 1
  }
  if (length > 8) throw new Error('invalid EBML size')
  let value = firstByte & (mask - 1)
  let unknown = (firstByte & (mask - 1)) === (mask - 1)
  for (let index = 1; index < length; index += 1) {
    const byte = bytes[position + index]
    if (byte !== 0xff) unknown = false
    value = value * 256 + byte
  }
  return { value: unknown ? null : value, length }
}

/**
 * Read a full EBML element header.
 * @param {Uint8Array} bytes Source byte buffer.
 * @param {number} position Offset to read from.
 * @returns {{id: number, idLength: number, size: number | null, length: number, dataStart: number}} Header data.
 */
export function readElementHeader(bytes, position) {
  const elementId = readElementId(bytes, position)
  const elementSize = readElementSize(bytes, position + elementId.length)
  return {
    id: elementId.value,
    idLength: elementId.length,
    size: elementSize.value,
    length: elementId.length + elementSize.length,
    dataStart: position + elementId.length + elementSize.length,
  }
}

/**
 * Encode an EBML variable-length size field.
 * @param {number} value Non-negative payload size.
 * @returns {Uint8Array} Encoded size bytes.
 */
export function encodeElementSize(value) {
  for (let length = 1; length <= 8; length += 1) {
    const maximum = Math.pow(2, 7 * length) - 2
    if (value <= maximum) {
      const encoded = new Uint8Array(length)
      let remainder = value
      for (let index = length - 1; index >= 0; index -= 1) {
        encoded[index] = remainder % 256
        remainder = Math.floor(remainder / 256)
      }
      encoded[0] |= 0x80 >> (length - 1)
      return encoded
    }
  }
  throw new Error('EBML size too large')
}

/**
 * Concatenate byte arrays into one buffer.
 * @param {Uint8Array[]} parts Byte chunks to concatenate.
 * @returns {Uint8Array} Combined bytes.
 */
export function concatenateBytes(parts) {
  let totalLength = 0
  for (const part of parts) totalLength += part.length
  const combined = new Uint8Array(totalLength)
  let offset = 0
  for (const part of parts) {
    combined.set(part, offset)
    offset += part.length
  }
  return combined
}

/**
 * Build a complete EBML element from an ID and payload.
 * @param {number} elementId Numeric element ID.
 * @param {Uint8Array} payload Element payload bytes.
 * @returns {Uint8Array} Serialized element bytes.
 */
export function buildElement(elementId, payload) {
  const idBytes = encodeElementId(elementId)
  const sizeBytes = encodeElementSize(payload.length)
  const element = new Uint8Array(
    idBytes.length + sizeBytes.length + payload.length,
  )
  element.set(idBytes, 0)
  element.set(sizeBytes, idBytes.length)
  element.set(payload, idBytes.length + sizeBytes.length)
  return element
}

/**
 * Encode an unsigned integer as minimal big-endian bytes.
 * @param {number} value Non-negative integer value.
 * @param {number} fixedLength Optional fixed byte length.
 * @returns {Uint8Array} Encoded integer bytes.
 */
export function encodeUnsignedInteger(value, fixedLength = 0) {
  let length = 1
  let tempValue = value
  while (tempValue >= 256) {
    tempValue = Math.floor(tempValue / 256)
    length += 1
  }
  if (fixedLength) length = fixedLength
  const encoded = new Uint8Array(length)
  let remainder = value
  for (let index = length - 1; index >= 0; index -= 1) {
    encoded[index] = remainder % 256
    remainder = Math.floor(remainder / 256)
  }
  return encoded
}

/**
 * Build an EBML unsigned integer element.
 * @param {number} elementId Numeric element ID.
 * @param {number} value Non-negative integer value.
 * @param {number} fixedLength Optional fixed byte length.
 * @returns {Uint8Array} Serialized element bytes.
 */
export function buildUnsignedElement(elementId, value, fixedLength = 0) {
  return buildElement(elementId, encodeUnsignedInteger(value, fixedLength))
}

/**
 * Decode a big-endian unsigned integer from a byte range.
 * @param {Uint8Array} bytes Source bytes.
 * @param {number} start Inclusive start offset.
 * @param {number} end Exclusive end offset.
 * @returns {number} Decoded integer value.
 */
export function readUnsignedInteger(bytes, start, end) {
  let value = 0
  for (let index = start; index < end; index += 1) {
    value = value * 256 + bytes[index]
  }
  return value
}

/**
 * Build an EBML 64-bit float element.
 * @param {number} elementId Numeric element ID.
 * @param {number} value Floating point value.
 * @returns {Uint8Array} Serialized element bytes.
 */
export function buildFloat64Element(elementId, value) {
  const payload = new Uint8Array(8)
  new DataView(payload.buffer).setFloat64(0, value, false)
  return buildElement(elementId, payload)
}
