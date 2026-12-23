"""Binary WebSocket packet format: 4-byte big-endian JSON length + JSON + payload."""
import json
import struct
from typing import Any

MAX_HEADER_BYTES = 1 << 20


def encode_packet(
    header: dict[str, Any],
    payload: bytes = b"",
) -> bytes:
    """Encode a JSON header and binary payload into one WebSocket packet."""
    raw_header = json.dumps(header, ensure_ascii=False).encode("utf-8")
    return struct.pack(">I", len(raw_header)) + raw_header + payload


def decode_packet(data: bytes) -> tuple[dict[str, Any], bytes]:
    """Decode a WebSocket packet and return its header dictionary and payload."""
    if len(data) < 4:
        raise ValueError("packet too short")
    header_length = struct.unpack(">I", data[:4])[0]
    if (
        header_length <= 0
        or header_length > MAX_HEADER_BYTES
        or 4 + header_length > len(data)
    ):
        raise ValueError("invalid packet header length")
    header = json.loads(data[4 : 4 + header_length].decode("utf-8"))
    return header, data[4 + header_length :]
