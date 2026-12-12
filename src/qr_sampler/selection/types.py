"""Data types for the token selection subsystem."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Result of CDF-based token selection.

    Attributes:
        token_id: Vocabulary index of the selected token.
        token_rank: Rank among probability-sorted candidates (0 = most probable).
        token_prob: Probability of the selected token after filtering.
        num_candidates: Number of tokens surviving top-k and top-p filtering.
        diagnostics: Additional info (CDF details, filtering stats).
        choice_entropy: Effective choice entropy ``-sum q ln q`` in nats of
            the distribution the draw selected from (after temperature,
            top-k, min-p, top-p and renormalisation). ``exp`` of it is the
            effective number of choices. 0.0 for a single candidate and for
            greedy selection. It never depends on ``u``.
    """

    token_id: int
    token_rank: int
    token_prob: float
    num_candidates: int
    diagnostics: dict[str, Any]
    choice_entropy: float = 0.0
