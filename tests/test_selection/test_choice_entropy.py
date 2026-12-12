"""Effective choice entropy: ``-sum q ln q`` (nats) of the distribution the draw selects from.

``q`` is the final distribution after temperature, top-k, min-p, top-p and
renormalisation. Every selection path returns it on ``SelectionResult``; it
never depends on ``u``, and reading it never changes which token is selected.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from qr_sampler.selection.selector import TokenSelector

# -(0.95 ln 0.95 + 0.05 ln 0.05) = -(0.95 * -0.0512932944 + 0.05 * -2.9957322736)
#                                = 0.0487286297 + 0.1497866137
HAND_95 = 0.19851524334587

SELECTOR = TokenSelector()


def _entropy_of(probs: np.ndarray) -> float:
    """Reference: the entropy of the renormalised non-zero entries, computed independently."""
    q = probs[probs > 0].astype(np.float64)
    q = q / q.sum()
    return float(-(q * np.log(q)).sum())


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return np.asarray(e / e.sum())


class TestValues:
    def test_eight_equally_likely_survivors_give_ln_8(self) -> None:
        result = SELECTOR.select(np.zeros(8), 1.0, 0, 1.0, 0.3)
        assert result.num_candidates == 8
        assert result.choice_entropy == pytest.approx(math.log(8), abs=1e-12)

    def test_eight_equal_survivors_of_top_k_in_a_larger_vocabulary(self) -> None:
        logits = np.full(1000, -5.0)
        logits[[3, 77, 140, 300, 512, 640, 800, 999]] = 2.0
        result = SELECTOR.select(logits, 0.7, 8, 1.0, 0.9)
        assert result.num_candidates == 8
        assert result.choice_entropy == pytest.approx(math.log(8), abs=1e-12)

    def test_one_token_at_95_percent_matches_the_hand_value(self) -> None:
        logits = np.log(np.array([0.95, 0.05]))
        result = SELECTOR.select(logits, 1.0, 0, 1.0, 0.5)
        assert result.choice_entropy == pytest.approx(HAND_95, abs=1e-12)

    def test_temperature_acts_before_the_entropy(self) -> None:
        logits = np.log(np.array([0.95, 0.05]))
        hot = SELECTOR.select(logits, 2.0, 0, 1.0, 0.5)
        assert hot.choice_entropy == pytest.approx(_entropy_of(_softmax(logits / 2.0)), abs=1e-12)
        assert hot.choice_entropy > HAND_95

    def test_top_p_gives_the_entropy_of_what_survives(self) -> None:
        probs = np.array([0.5, 0.25, 0.15, 0.06, 0.04])
        result = SELECTOR.select(np.log(probs), 1.0, 0, 0.85, 0.2)
        assert result.num_candidates == 3
        assert result.choice_entropy == pytest.approx(_entropy_of(probs[:3]), abs=1e-12)

    def test_top_k_gives_the_entropy_of_what_survives(self) -> None:
        probs = np.array([0.4, 0.3, 0.2, 0.06, 0.04])
        result = SELECTOR.select(np.log(probs), 1.0, 2, 1.0, 0.2)
        assert result.num_candidates == 2
        assert result.choice_entropy == pytest.approx(_entropy_of(probs[:2]), abs=1e-12)

    @pytest.mark.parametrize("truncate_first", [False, True])
    def test_min_p_gives_the_entropy_of_what_survives(self, truncate_first: bool) -> None:
        probs = np.array([0.4, 0.3, 0.2, 0.06, 0.04])
        result = SELECTOR.select(
            np.log(probs), 1.0, 0, 1.0, 0.2, min_p=0.25, truncate_first=truncate_first
        )
        # 0.25 * 0.4 = 0.1: the last two are cut.
        assert result.num_candidates == 3
        assert result.choice_entropy == pytest.approx(_entropy_of(probs[:3]), abs=1e-12)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"top_k": 1, "top_p": 1.0},
            {"top_k": 0, "top_p": 0.1},
            {"top_k": 0, "top_p": 1.0, "min_p": 0.99},
            {"top_k": 0, "top_p": 1.0, "min_p": 0.99, "truncate_first": True},
        ],
    )
    def test_one_candidate_gives_zero(self, kwargs: dict[str, Any]) -> None:
        logits = np.array([3.0, 1.0, 0.5, -1.0])
        result = SELECTOR.select(logits, 1.0, u=0.7, **kwargs)
        assert result.num_candidates == 1
        assert result.choice_entropy == 0.0

    @pytest.mark.parametrize("truncate_first", [False, True])
    def test_greedy_gives_zero(self, truncate_first: bool) -> None:
        result = SELECTOR.select(
            np.array([1.0, 2.0, 0.0]), 0.0, 0, 1.0, 0.5, truncate_first=truncate_first
        )
        assert result.choice_entropy == 0.0


class TestEveryPath:
    """Each path (full vocabulary, compacted top-k, truncate-first, the CDF head
    and the full sort behind it) gives the reference value."""

    @pytest.mark.parametrize(
        ("vocab", "top_k", "top_p", "min_p", "truncate_first"),
        [
            (64, 0, 1.0, 0.0, False),
            (64, 10, 0.9, 0.05, False),
            (64, 0, 0.9, 0.1, True),
            (5000, 0, 1.0, 0.0, False),  # every token survives: beyond the CDF head
            (5000, 0, 0.95, 0.0, False),
            (5000, 0, 1.0, 0.02, False),  # survivors fit in the CDF head
            (5000, 300, 1.0, 0.0, False),
            (5000, 0, 0.9, 0.05, True),
        ],
    )
    def test_matches_the_reference(
        self, vocab: int, top_k: int, top_p: float, min_p: float, truncate_first: bool
    ) -> None:
        rng = np.random.default_rng(vocab + top_k)
        for _ in range(10):
            logits = rng.normal(0.0, 2.0, vocab)
            u = float(rng.uniform(1e-6, 1 - 1e-6))
            result = SELECTOR.select(
                logits,
                0.8,
                top_k,
                top_p,
                u,
                min_p=min_p,
                truncate_first=truncate_first,
                want_candidates=True,
            )
            q = np.array([p for _, p in result.diagnostics["candidates"]])
            assert len(q) == result.num_candidates
            assert result.choice_entropy == pytest.approx(_entropy_of(q), rel=1e-9, abs=1e-12)
            assert 0.0 <= result.choice_entropy <= math.log(result.num_candidates) + 1e-9


class TestIndependentOfTheDraw:
    @pytest.mark.parametrize(
        ("vocab", "top_k", "top_p"), [(64, 0, 1.0), (5000, 0, 1.0), (5000, 0, 0.9), (5000, 50, 1.0)]
    )
    def test_the_value_does_not_depend_on_u(self, vocab: int, top_k: int, top_p: float) -> None:
        logits = np.random.default_rng(5).normal(0.0, 2.0, vocab)
        # u near 1 takes the CDF head's escalation to the full sort.
        values = {
            SELECTOR.select(logits, 0.9, top_k, top_p, u).choice_entropy
            for u in (1e-9, 0.1, 0.5, 0.9, 0.999, 1 - 1e-12)
        }
        reference = SELECTOR.select(logits, 0.9, top_k, top_p, 0.5).choice_entropy
        assert all(v == pytest.approx(reference, rel=1e-12) for v in values)

    def test_the_selected_token_is_the_same_as_before(self) -> None:
        """The bracket helper still returns its six values, unchanged."""
        probs = np.array([0.5, 0.3, 0.2])
        assert TokenSelector._cdf_select_bracket(probs, 0.6) == (1, 1, 0.3, 3, 0.5, 0.8)
        full = TokenSelector._cdf_select_entropy(probs, 0.6)
        assert full[:6] == (1, 1, 0.3, 3, 0.5, 0.8)
        assert full[6] == pytest.approx(_entropy_of(probs), abs=1e-12)
