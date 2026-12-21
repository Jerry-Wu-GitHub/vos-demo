"""Binary WebSocket packet format: 4-byte big-endian JSON length + JSON + payload."""
import json
import struct

MAX_HEADER = 1 << 20


def encode_packet(header: dict, payload: bytes = b"") -> bytes:
    raw = json.dumps(header, ensure_ascii=False).encode("utf-8")
    return struct.pack(">I", len(raw)) + raw + payload


def decode_packet(data: bytes):
    if len(data) < 4:
        raise ValueError("packet too short")
    length = struct.unpack(">I", data[:4])[0]
    if length <= 0 or length > MAX_HEADER or 4 + length > len(data):
        raise ValueError("invalid packet header length")
    header = json.loads(data[4:4 + length].decode("utf-8"))
    return header, data[4 + length:]
