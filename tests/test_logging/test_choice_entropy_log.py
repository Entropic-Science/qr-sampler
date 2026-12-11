"""``choice_entropy`` on the token record and in the token log row.

It describes the distribution the draw selected from, so it is the same
whichever source served the bytes, a fallback token included, and it sits next
to ``shannon_entropy`` (the model's distribution before the sampler acts).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from qr_sampler.amplification.registry import AmplifierRegistry
from qr_sampler.config import QRSamplerConfig
from qr_sampler.core.pipeline import SamplingPipeline
from qr_sampler.entropy.base import EntropySource
from qr_sampler.entropy.fallback import FallbackEntropySource
from qr_sampler.entropy.mock import MockUniformSource
from qr_sampler.entropy.system import SystemEntropySource
from qr_sampler.exceptions import EntropyUnavailableError
from qr_sampler.logging.logger import SamplingLogger
from qr_sampler.logging.token_log import sober_row
from qr_sampler.selection.selector import TokenSelector
from qr_sampler.temperature.registry import TemperatureStrategyRegistry

VOCAB = 64


class _Down(EntropySource):
    """A primary that never serves, so every token is a fallback token."""

    @property
    def name(self) -> str:
        return "down"

    @property
    def is_available(self) -> bool:
        return False

    def get_random_bytes(self, n: int) -> bytes:
        raise EntropyUnavailableError("down")

    def close(self) -> None:
        pass


def _config(**overrides: Any) -> QRSamplerConfig:
    return QRSamplerConfig(_env_file=None, **overrides)  # type: ignore[call-arg]


def _pipeline(source: EntropySource, config: QRSamplerConfig) -> SamplingPipeline:
    return SamplingPipeline(
        entropy_source=source,
        amplifier=AmplifierRegistry.build(config),
        strategy=TemperatureStrategyRegistry.build(config, VOCAB),
        selector=TokenSelector(),
        sampling_logger=SamplingLogger(config),
        config=config,
    )


def _logits(seed: int = 17) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 2.0, VOCAB).astype(np.float32)


@pytest.fixture
def config() -> QRSamplerConfig:
    return _config(top_k=20, top_p=0.9, sample_count=4800)


class TestRecord:
    def test_the_record_and_the_row_carry_it(self, config: QRSamplerConfig) -> None:
        source = MockUniformSource(seed=1)
        record = _pipeline(source, config).sample_token(_logits(), want_candidates=True).record
        q = np.array([p for _, p in record.top_entries or ()], dtype=np.float64)
        expected = float(-(q * np.log(q)).sum())
        assert record.choice_entropy == pytest.approx(expected, rel=1e-6)
        assert 0.0 < record.choice_entropy < math.log(record.num_candidates) + 1e-9
        # It is not the model's entropy: truncation lowered it.
        assert record.choice_entropy != pytest.approx(record.shannon_entropy)
        row = sober_row(4, record)
        assert row["choice_entropy"] == pytest.approx(record.choice_entropy, rel=1e-9)
        assert "shannon_entropy" not in row

    def test_the_value_does_not_depend_on_the_source(self, config: QRSamplerConfig) -> None:
        values = []
        for source in (
            MockUniformSource(seed=1),
            MockUniformSource(seed=99),
            SystemEntropySource(),
        ):
            for _step in range(3):
                values.append(
                    _pipeline(source, config).sample_token(_logits()).record.choice_entropy
                )
            source.close()
        assert all(v == pytest.approx(values[0], rel=1e-12) for v in values)

    def test_a_fallback_token_carries_it(self, config: QRSamplerConfig) -> None:
        logits = _logits()
        healthy = _pipeline(MockUniformSource(seed=3), config).sample_token(logits).record
        source = FallbackEntropySource(_Down(), MockUniformSource(seed=3))
        record = _pipeline(source, config).sample_token(logits).record
        assert record.entropy_is_fallback is True
        assert record.choice_entropy == pytest.approx(healthy.choice_entropy, rel=1e-12)
        assert sober_row(0, record)["choice_entropy"] == pytest.approx(record.choice_entropy)

    def test_one_candidate_logs_zero(self) -> None:
        config = _config(top_k=1, sample_count=4800)
        record = _pipeline(MockUniformSource(seed=1), config).sample_token(_logits()).record
        assert record.num_candidates == 1
        assert record.choice_entropy == 0.0
        assert sober_row(0, record)["choice_entropy"] == 0.0
