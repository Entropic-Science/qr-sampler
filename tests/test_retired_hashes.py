"""Search gate: no hash is selectable as entropy conditioning (R8, acceptance 3).

``hash_truncate`` and its four hashes (SHA-256, SHA-512, SHA3-256,
BLAKE2b) were retired in favour of ``aes128``. This test walks the shipped
source, the deployment files and the README, and fails if a hash name or
a retired key comes back as a conditioning choice.

Allowed, because they are not the retired conditioning (R11):

- OpenEntropy's own conditioning (``oe_conditioning``, values ``sha256``
  and ``vonneumann``) and its files;
- SHA-256 used for integrity (``hashlib``, provenance digests, file and
  pool hashes, the proto pin);
- the lines that say the hashes were retired.
"""

from __future__ import annotations

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent

_SCANNED: tuple[Path, ...] = (
    _ROOT / "src" / "qr_sampler",
    _ROOT / "deployments",
    _ROOT / "README.md",
)
_SUFFIXES = {".py", ".yaml", ".yml", ".md", ".example", ".toml", ".json"}

#: The four retired hash names as identifiers (a conditioning choice).
_HASH_NAMES = re.compile(r"\b(sha256|sha512|sha3_256|blake2b)\b")
#: The retired mode, its per-request keys and its gRPC headers.
_RETIRED_NAMES = re.compile(
    r"hash_truncate|conditioning_hash|conditioning_in_bytes|conditioning_keep_bytes"
    r"|qr-conditioning-hash|qr-conditioning-in-bytes|qr-conditioning-keep-bytes"
    r"|CONDITIONING_HASH|CONDITIONING_IN_BYTES|CONDITIONING_KEEP_BYTES"
)

#: A line containing one of these is not a conditioning choice.
_ALLOWED_MARKERS: tuple[str, ...] = (
    "oe_conditioning",
    "OE_CONDITIONING",
    "OpenEntropy",
    "hashlib.",
    "sha256 pin",
    "served bytes' sha256",
    "Its sha256 is in every provenance",
)
#: Lines that state the retirement (or implement the refusal) may name it.
_RETIREMENT_MARKERS: tuple[str, ...] = ("retire", "RETIRE")


def _files() -> list[Path]:
    files: list[Path] = []
    for base in _SCANNED:
        candidates = [base] if base.is_file() else sorted(base.rglob("*"))
        for path in candidates:
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if "openentropy" in path.as_posix().lower():
                continue  # OpenEntropy's own conditioning (R11)
            if path.suffix not in _SUFFIXES and not path.name.endswith(".env.example"):
                continue
            files.append(path)
    return files


def _offenders(pattern: re.Pattern[str], allowed: tuple[str, ...]) -> list[str]:
    hits: list[str] = []
    for path in _files():
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        for number, line in enumerate(lines, 1):
            if not pattern.search(line):
                continue
            # A retirement statement may wrap: look at the line and its neighbours.
            context = " ".join(lines[max(0, number - 3) : number + 2])
            if any(marker in line for marker in allowed) or any(
                marker in context for marker in _RETIREMENT_MARKERS
            ):
                continue
            hits.append(f"{path.relative_to(_ROOT)}:{number}: {line.strip()}")
    return hits


def test_the_walk_finds_the_tree() -> None:
    files = _files()
    assert any(p.name == "conditioning.py" for p in files)
    assert any(p.name == "qr-server.env.example" for p in files)


def test_no_hash_is_a_conditioning_choice() -> None:
    hits = _offenders(_HASH_NAMES, _ALLOWED_MARKERS)
    assert hits == [], "a retired hash is named as conditioning:\n" + "\n".join(hits)


def test_retired_names_appear_only_where_they_are_refused() -> None:
    hits = _offenders(_RETIRED_NAMES, ())
    assert hits == [], "hash_truncate is offered somewhere:\n" + "\n".join(hits)
