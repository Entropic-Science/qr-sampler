"""Base classes for signal amplification.

Defines the abstract interface and result type for converting raw entropy
bytes into a uniform float u in (eps, 1-eps).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Reference:
    """The raw reference a draw's statistic is compared with (spec 5.3).

    Sent by the entropy server with the bytes of a raw draw that asked for a
    ``frozen`` or ``sliding`` reference (``ref_mean`` and ``ref_se`` of the
    response). With it the ``zscore_mean`` amplifier computes
    ``z = (M - mean) / se`` instead of comparing ``M`` with the ideal byte.

    Attributes:
        mean: The reference mean of the draw's byte mean.
        se: The standard error of the draw's byte mean (> 0).
        kind: What the server applied: ``"frozen"`` or ``"sliding"``.
    """

    mean: float
    se: float
    kind: str = ""


@dataclass(frozen=True, slots=True)
class AmplificationResult:
    """Result of signal amplification.

    Attributes:
        u: Uniform value in (eps, 1-eps), used for CDF-based token selection.
        diagnostics: Additional info (sample_mean, z_score, sem, sample_count).
    """

    u: float
    diagnostics: dict[str, Any]


class SignalAmplifier(ABC):
    """Abstract base class for signal amplification algorithms.

    Implementations convert raw entropy bytes into a single uniform float
    suitable for CDF-based token selection. The amplification process is
    designed to preserve even tiny biases in the entropy source while
    mapping the aggregate statistic to a well-defined uniform distribution
    under the null hypothesis.
    """

    @abstractmethod
    def amplify(self, raw_bytes: bytes, reference: Reference | None = None) -> AmplificationResult:
        """Convert raw entropy bytes into a uniform float u in (eps, 1-eps).

        Args:
            raw_bytes: Raw entropy bytes from an entropy source.
            reference: The raw reference the server applied, or ``None`` for
                the amplifier's own baseline. Only ``zscore_mean`` (and
                ``zscore_thought``, which shares its per-token path) uses one;
                the config refuses a reference with any other amplifier.

        Returns:
            AmplificationResult containing the uniform value and diagnostics.

        Raises:
            SignalAmplificationError: If raw_bytes is empty or computation fails.
        """
