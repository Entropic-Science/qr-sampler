"""Hand-written protobuf message stubs for the entropy service.

These are lightweight message classes that mirror the ``entropy_service.proto``
definition using **standard protobuf wire encoding** (primitives from
:mod:`qr_sampler.proto.wire`). They produce bytes
identical to ``protoc``-generated code, making them compatible with any
standard gRPC server (including ``grpcurl``).

Wire format reference (proto3):
- Varint fields (int32, int64, uint32, uint64, bool): tag = (field_number << 3 | 0),
  then LEB128-encoded value (negative int32/int64 as ten-byte two's complement)
- Fixed64 fields (``double``): tag = (field_number << 3 | 1), then 8 bytes LE
- Length-delimited fields: tag = (field_number << 3 | 2), then varint length, then raw bytes
- Default-valued fields (0, 0.0, false, empty bytes, empty string) are omitted from
  the wire; fields are written in field-number order, as ``protoc`` output is;
  a repeated occurrence of a field decodes last-field-wins

The draw context (request fields 3-10) and the confirmations and raw-reference
fields (response fields 5-17) are the contract of spec section 2.3 shared with
Qbert0G. Both are proto3 additions: an older peer skips them.

If the proto definition changes, update these stubs or regenerate with
``grpc_tools.protoc``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, ClassVar

from qr_sampler.proto.wire import (
    decode_fixed64,
    decode_varint,
    encode_fixed64,
    encode_tag,
    encode_varint,
)

# ---------------------------------------------------------------------------
# Table-driven codec shared by both messages
# ---------------------------------------------------------------------------

#: Field kinds: ``int`` (signed varint: int32/int64), ``uint`` (unsigned
#: varint: uint32/uint64), ``bool``, ``str``, ``bytes``, ``double``.
_Spec = tuple[tuple[str, int, str], ...]

_U64 = (1 << 64) - 1


def _encode(message: Any, spec: _Spec) -> bytes:
    parts: list[bytes] = []
    for name, number, kind in spec:
        value = getattr(message, name)
        if kind in ("int", "uint"):
            if value:
                parts.append(encode_tag(number, 0))
                parts.append(encode_varint(int(value) & _U64))
        elif kind == "bool":
            if value:
                parts.append(encode_tag(number, 0))
                parts.append(b"\x01")
        elif kind == "double":
            if value != 0.0:
                parts.append(encode_tag(number, 1))
                parts.append(encode_fixed64(float(value)))
        else:  # str / bytes
            raw = value.encode("utf-8") if kind == "str" else bytes(value)
            if raw:
                parts.append(encode_tag(number, 2))
                parts.append(encode_varint(len(raw)))
                parts.append(raw)
    return b"".join(parts)


def _decode(data: bytes, spec: _Spec) -> dict[str, Any]:
    by_number = {number: (name, kind) for name, number, kind in spec}
    values: dict[str, Any] = {}
    offset = 0
    while offset < len(data):
        tag, offset = decode_varint(data, offset)
        number = tag >> 3
        wire_type = tag & 0x07
        known = by_number.get(number)
        if wire_type == 0:
            raw_int, offset = decode_varint(data, offset)
            if known is not None:
                name, kind = known
                if kind == "bool":
                    values[name] = raw_int != 0
                elif kind == "int":
                    raw_int &= _U64
                    values[name] = raw_int - (1 << 64) if raw_int >> 63 else raw_int
                elif kind == "uint":
                    values[name] = raw_int
        elif wire_type == 1:
            if known is not None and known[1] == "double":
                values[known[0]], offset = decode_fixed64(data, offset)
            else:
                offset += 8  # Skip unknown 64-bit fields
        elif wire_type == 2:
            length, offset = decode_varint(data, offset)
            raw = data[offset : offset + length]
            offset += length
            if known is not None:
                name, kind = known
                if kind == "str":
                    values[name] = raw.decode("utf-8")
                elif kind == "bytes":
                    values[name] = raw
        elif wire_type == 5:
            offset += 4  # Skip unknown 32-bit fields
        else:
            break  # Unknown wire type — stop parsing
    return values


# ---------------------------------------------------------------------------
# Message classes
# ---------------------------------------------------------------------------


@dataclass
class EntropyRequest:
    """Entropy generation request message (``qr_entropy.EntropyRequest``).

    Attributes:
        bytes_needed: Number of random bytes requested (field 1, int32).
        sequence_id: Correlates request to response in streaming mode (field 2, int64).
        reply_id: The reply this draw belongs to; ``""`` = none (field 3, string).
        token_index: Position of the token in the reply (field 4, uint32).
        seed: Control seed, for PRNG controls only (field 5, uint64).
        has_seed: Whether ``seed`` is set (field 6, bool).
        request_class: ``"interactive"`` or ``"research"``; ``""`` = interactive
            (field 7, string).
        reference: ``""``, ``"ideal"``, ``"frozen"`` or ``"sliding"`` (field 8, string).
        device: Card pin; ``""`` = the server chooses (field 9, string).
        end_of_reply: Releases the reply's card; ``bytes_needed`` is 0 (field 10, bool).
    """

    bytes_needed: int = 0
    sequence_id: int = 0
    reply_id: str = ""
    token_index: int = 0
    seed: int = 0
    has_seed: bool = False
    request_class: str = ""
    reference: str = ""
    device: str = ""
    end_of_reply: bool = False

    _SPEC: ClassVar[_Spec] = (
        ("bytes_needed", 1, "int"),
        ("sequence_id", 2, "int"),
        ("reply_id", 3, "str"),
        ("token_index", 4, "uint"),
        ("seed", 5, "uint"),
        ("has_seed", 6, "bool"),
        ("request_class", 7, "str"),
        ("reference", 8, "str"),
        ("device", 9, "str"),
        ("end_of_reply", 10, "bool"),
    )

    def SerializeToString(self) -> bytes:  # noqa: N802
        """Serialize to standard protobuf wire format (defaults omitted)."""
        return _encode(self, self._SPEC)

    @classmethod
    def FromString(cls, data: bytes) -> EntropyRequest:  # noqa: N802
        """Deserialize from standard protobuf wire format."""
        return cls(**_decode(data, cls._SPEC))


@dataclass
class EntropyResponse:
    """Entropy generation response message (``qr_entropy.EntropyResponse``).

    Attributes:
        data: Random bytes (field 1, bytes).
        sequence_id: Matches the request's ``sequence_id`` (field 2, int64).
        generation_timestamp_ns: When physical entropy was generated in
            nanoseconds (field 3, int64).
        device_id: The source that served: card or control (field 4, string).
        api_level: 2 for the draw-context contract; 0 from an older server
            (field 5, uint32).
        keying: Controls only: ``"seed"``, ``"reply"`` or ``"nonce"`` (field 6).
        ref_applied: ``"frozen"`` or ``"sliding"``; ``""`` when none was asked (field 7).
        ref_stat: Byte mean of the raw draw (field 8, double).
        ref_mean: Reference mean that was applied (field 9, double).
        ref_se: Standard error that was applied (field 10, double).
        z_frozen: z against the frozen reference (field 11, double).
        z_sliding: z against the sliding reference (field 12, double).
        has_sliding: ``False`` while the window is empty (field 13, bool).
        ref_fingerprint_sha256: Hash of the fingerprint file (field 14, string).
        ref_window_draws: The configured window W (field 15, uint32).
        ref_window_fill: Draws in the window for this draw (field 16, uint32).
        ref_window_bytes: Bytes in the window for this draw (field 17, uint64).
        server_version: The server's package version; ``""`` from an older
            server (field 18, string).
    """

    data: bytes = field(default_factory=bytes)
    sequence_id: int = 0
    generation_timestamp_ns: int = 0
    device_id: str = ""
    api_level: int = 0
    keying: str = ""
    ref_applied: str = ""
    ref_stat: float = 0.0
    ref_mean: float = 0.0
    ref_se: float = 0.0
    z_frozen: float = 0.0
    z_sliding: float = 0.0
    has_sliding: bool = False
    ref_fingerprint_sha256: str = ""
    ref_window_draws: int = 0
    ref_window_fill: int = 0
    ref_window_bytes: int = 0
    server_version: str = ""

    _SPEC: ClassVar[_Spec] = (
        ("data", 1, "bytes"),
        ("sequence_id", 2, "int"),
        ("generation_timestamp_ns", 3, "int"),
        ("device_id", 4, "str"),
        ("api_level", 5, "uint"),
        ("keying", 6, "str"),
        ("ref_applied", 7, "str"),
        ("ref_stat", 8, "double"),
        ("ref_mean", 9, "double"),
        ("ref_se", 10, "double"),
        ("z_frozen", 11, "double"),
        ("z_sliding", 12, "double"),
        ("has_sliding", 13, "bool"),
        ("ref_fingerprint_sha256", 14, "str"),
        ("ref_window_draws", 15, "uint"),
        ("ref_window_fill", 16, "uint"),
        ("ref_window_bytes", 17, "uint"),
        ("server_version", 18, "str"),
    )

    def SerializeToString(self) -> bytes:  # noqa: N802
        """Serialize to standard protobuf wire format (defaults omitted)."""
        return _encode(self, self._SPEC)

    @classmethod
    def FromString(cls, data: bytes) -> EntropyResponse:  # noqa: N802
        """Deserialize from standard protobuf wire format."""
        return cls(**_decode(data, cls._SPEC))


#: Field names of each message in field-number order (test introspection).
REQUEST_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(EntropyRequest))
RESPONSE_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(EntropyResponse))
