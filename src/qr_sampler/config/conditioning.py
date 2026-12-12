"""Entropy conditioning: what the entropy server does to raw bytes before serving.

Two modes, selected per request with ``conditioning_mode``:

- ``raw`` (default) — the server's measured bytes, untouched.
- ``aes128`` — the server encrypts its raw read with AES-128, one
  16-byte block at a time under one public key (no chaining, no counter,
  no mixing with earlier reads), and serves only the first
  ``(128 - conditioning_discard_bits) / 8`` bytes of each output block.
  This is the conditioning the ANU QRNG service publishes. At the
  defaults (all-zero key, 80 bits discarded) every 16 raw bytes give 6
  served bytes.

The transform itself runs on the entropy server (Qbert0G,
``qbert0g.profiles.aes128_truncate`` is the normative definition); this
package never encrypts. This module only carries the selection:
validation, the gRPC metadata that asks for it, and the canonical string
the server echoes back.

The key is public. It is a setting like any other: echoed by the
server, written to every token record, never redacted.

Two rules are fixed and mirror the server's: the key is exactly 128 bits
(32 hexadecimal characters), and the bits discarded are a whole number
of bytes between 64 and 120, so at most half of every block is served.

``hash_truncate`` (SHA-256, SHA-512, SHA3-256, BLAKE2b) was retired.
Its mode and its three per-request keys are refused with
:data:`RETIREMENT_MESSAGE` wherever they arrive.

This module is deliberately dependency-free (stdlib only) so the config
model can validate with it and the gRPC source can send with it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

#: Accepted ``conditioning_mode`` values.
CONDITIONING_MODES: Final[frozenset[str]] = frozenset({"raw", "aes128"})

#: Bytes per AES block (input and output).
AES_BLOCK_BYTES: Final[int] = 16

#: Accepted ``conditioning_discard_bits`` values: whole bytes, at least half.
DISCARD_BITS_ALLOWED: Final[tuple[int, ...]] = (64, 72, 80, 88, 96, 104, 112, 120)

#: Defaults of the two parameters (the ANU service's selection).
DEFAULT_KEY: Final[str] = "0" * 32
DEFAULT_DISCARD_BITS: Final[int] = 80

#: Refusal text for bits discarded outside :data:`DISCARD_BITS_ALLOWED`.
HALF_RULE_MESSAGE: Final[str] = (
    "Bits discarded must be a whole number of bytes between 64 and 120. "
    "Serving more than half of each block may compromise the integrity of the signal."
)

#: Refusal text for the retired hash conditioning, wherever it is named.
RETIREMENT_MESSAGE: Final[str] = (
    "`hash_truncate` conditioning (SHA-256, SHA-512, SHA3-256, BLAKE2b) was "
    "retired. Use mode `aes128` with a key and the bits discarded."
)

#: The retired mode value.
RETIRED_MODE: Final[str] = "hash_truncate"

#: The retired per-request keys (``vllm_xargs``), refused on sight.
RETIRED_KEYS: Final[frozenset[str]] = frozenset(
    {"qr_conditioning_hash", "qr_conditioning_in_bytes", "qr_conditioning_keep_bytes"}
)

#: gRPC request metadata keys (the entropy server's contract).
MODE_HEADER: Final[str] = "qr-conditioning"
KEY_HEADER: Final[str] = "qr-conditioning-key"
DISCARD_BITS_HEADER: Final[str] = "qr-conditioning-discard-bits"
#: Initial-metadata key the server answers with: what it applied.
APPLIED_HEADER: Final[str] = "qr-conditioning-applied"

_HEX_DIGITS: Final[frozenset[str]] = frozenset("0123456789abcdef")


def _key_problem(key: str) -> str | None:
    if not isinstance(key, str) or len(key) != 32 or not set(key.lower()) <= _HEX_DIGITS:
        return f"conditioning_key must be exactly 128 bits (32 hexadecimal characters), got {key!r}"
    return None


def conditioning_problem(mode: str, key: str, discard_bits: int) -> str | None:
    """Why this selection is invalid, or ``None`` when it is fine.

    ``raw`` ignores the parameters (they keep their defaults on every
    raw request, so they cannot be required to be absent).
    """
    if mode == RETIRED_MODE:
        return RETIREMENT_MESSAGE
    if mode not in CONDITIONING_MODES:
        return f"conditioning_mode must be one of {sorted(CONDITIONING_MODES)}, got {mode!r}"
    if mode == "raw":
        return None
    key_problem = _key_problem(key)
    if key_problem is not None:
        return key_problem
    if isinstance(discard_bits, bool) or discard_bits not in DISCARD_BITS_ALLOWED:
        return HALF_RULE_MESSAGE
    return None


@dataclass(frozen=True, slots=True)
class Conditioning:
    """One request's conditioning selection.

    ``key`` is stored in lower case, as every echo and record writes it.
    """

    mode: str = "raw"
    key: str = DEFAULT_KEY
    discard_bits: int = DEFAULT_DISCARD_BITS

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", self.key.lower())

    @property
    def is_raw(self) -> bool:
        return self.mode == "raw"

    @property
    def kept_bytes(self) -> int:
        """Bytes served from each 16-byte output block (6 at the default)."""
        return (128 - self.discard_bits) // 8

    def canonical(self) -> str:
        """The string the server echoes, e.g. ``aes128;000...0;80``."""
        if self.is_raw:
            return "raw"
        return f"{self.mode};{self.key};{self.discard_bits}"

    def metadata(self) -> tuple[tuple[str, str], ...]:
        """gRPC metadata asking the server for this conditioning.

        Empty for ``raw``: a raw request is byte-identical on the wire to
        one from a client that knows nothing about conditioning.
        """
        if self.is_raw:
            return ()
        return (
            (MODE_HEADER, self.mode),
            (KEY_HEADER, self.key),
            (DISCARD_BITS_HEADER, str(self.discard_bits)),
        )

    def raw_bytes_needed(self, out_bytes: int) -> int:
        """Raw bytes the server reads to serve *out_bytes* (cost of a fetch).

        Whole blocks: ``ceil(out / kept_bytes) * 16`` (12,800 for the
        standard 4,800-byte draw at the default).
        """
        if self.is_raw:
            return out_bytes
        return -(-out_bytes // self.kept_bytes) * AES_BLOCK_BYTES


RAW = Conditioning()


def conditioning_of(mode: str, key: str, discard_bits: int) -> Conditioning:
    """The selection for a validated config's three fields.

    Parameters are dropped on ``raw`` so every raw selection is the one
    :data:`RAW` value regardless of the (unused) parameter values.
    """
    if mode == "raw":
        return RAW
    return Conditioning(mode=mode, key=key, discard_bits=discard_bits)
