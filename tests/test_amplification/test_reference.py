"""The raw reference (``qr_reference``): the amplifier and the config field.

Pins spec 5.3 and 5.6 on the qr-sampler side:

* without a reference the ``zscore_mean`` amplifier is what it was (``ideal``
  is today's behaviour bit for bit);
* with one, ``z = (M - reference.mean) / reference.se`` and
  ``u = Phi(z)``, clamped as before;
* ``frozen`` and ``sliding`` are refused unless the mode is raw, the source is
  gRPC-backed, the amplifier is ``zscore_mean`` and calibration is 0, and
  together with a non-default ``population_mean`` or ``population_std``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from qr_sampler.amplification import Reference
from qr_sampler.amplification.ecdf import ECDFAmplifier
from qr_sampler.amplification.zscore import ZScoreMeanAmplifier
from qr_sampler.amplification.zscore_thought import ZScoreThoughtAmplifier
from qr_sampler.config import QRSamplerConfig, resolve_config
from qr_sampler.exceptions import ConfigValidationError, SignalAmplificationError

_IDEAL_STD = math.sqrt((256**2 - 1) / 12)  # one uniform byte


def _config(**kwargs: Any) -> QRSamplerConfig:
    return QRSamplerConfig(_env_file=None, **kwargs)  # type: ignore[call-arg]


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _draw(n: int = 4800, offset: int = 0, seed: int = 7) -> bytes:
    """A draw of ``n`` bytes whose mean sits ``offset`` below 127.5 on average."""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 256, n, dtype=np.int64) - offset
    return bytes(np.clip(data, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------------------
# The amplifier
# ---------------------------------------------------------------------------


class TestAmplifierWithoutAReference:
    def test_none_is_the_ideal_byte_bit_for_bit(self) -> None:
        amp = ZScoreMeanAmplifier(_config())
        raw = _draw()
        m = float(np.frombuffer(raw, dtype=np.uint8).mean())
        sem = _IDEAL_STD / math.sqrt(len(raw))
        expected = _phi((m - 127.5) / sem)
        for result in (amp.amplify(raw), amp.amplify(raw, None)):
            assert result.u == expected
            assert result.diagnostics["sem"] == sem
            assert result.diagnostics["ref_mean"] == 127.5
            assert result.diagnostics["z_score"] == (m - 127.5) / sem

    def test_the_population_parameters_still_apply(self) -> None:
        amp = ZScoreMeanAmplifier(_config(population_mean=126.0, population_std=70.0))
        raw = _draw()
        m = float(np.frombuffer(raw, dtype=np.uint8).mean())
        result = amp.amplify(raw)
        assert result.u == _phi((m - 126.0) / (70.0 / math.sqrt(len(raw))))
        assert result.diagnostics["ref_mean"] == 126.0


class TestAmplifierWithAReference:
    def test_z_is_taken_against_the_servers_mean_and_standard_error(self) -> None:
        amp = ZScoreMeanAmplifier(_config())
        raw = _draw(offset=2)
        m = float(np.frombuffer(raw, dtype=np.uint8).mean())
        ref = Reference(mean=125.6, se=0.65, kind="frozen")
        result = amp.amplify(raw, ref)
        assert result.diagnostics["z_score"] == (m - 125.6) / 0.65
        assert result.diagnostics["sem"] == 0.65
        assert result.diagnostics["ref_mean"] == 125.6
        assert result.u == _phi((m - 125.6) / 0.65)

    def test_the_reference_moves_u_and_nothing_else(self) -> None:
        amp = ZScoreMeanAmplifier(_config())
        raw = _draw(offset=6)
        m = float(np.frombuffer(raw, dtype=np.uint8).mean())
        ideal = amp.amplify(raw)
        referenced = amp.amplify(raw, Reference(mean=m - 0.3, se=0.7))
        # The raw draw sits about 6 below the fair byte: ideal pins u near
        # zero, a reference near the device's own mean puts it back in the
        # middle.
        assert ideal.u < 1e-3
        assert 0.01 < referenced.u < 0.99
        assert ideal.diagnostics["sample_mean"] == referenced.diagnostics["sample_mean"]

    def test_the_clamp_still_applies(self) -> None:
        amp = ZScoreMeanAmplifier(_config())
        result = amp.amplify(bytes([255]) * 100, Reference(mean=100.0, se=0.01))
        assert result.u == 1.0 - _config().uniform_clamp_epsilon

    @pytest.mark.parametrize(
        ("mean", "se"),
        [(125.0, 0.0), (125.0, -0.5), (125.0, math.nan), (125.0, math.inf), (math.nan, 0.5)],
    )
    def test_an_unusable_reference_is_an_error(self, mean: float, se: float) -> None:
        amp = ZScoreMeanAmplifier(_config())
        with pytest.raises(SignalAmplificationError, match="raw reference"):
            amp.amplify(_draw(), Reference(mean=mean, se=se))

    def test_the_amplifier_keeps_no_state_from_a_reference(self) -> None:
        amp = ZScoreMeanAmplifier(_config())
        raw = _draw()
        before = amp.amplify(raw)
        amp.amplify(raw, Reference(mean=120.0, se=0.5))
        assert amp.amplify(raw) == before

    def test_zscore_thought_shares_the_per_token_path(self) -> None:
        raw = _draw(offset=1)
        ref = Reference(mean=126.0, se=0.6)
        thought = ZScoreThoughtAmplifier(_config()).amplify(raw, ref)
        mean = ZScoreMeanAmplifier(_config()).amplify(raw, ref)
        assert thought == mean

    def test_ecdf_takes_no_reference(self) -> None:
        amp = ECDFAmplifier(_config())
        with pytest.raises(SignalAmplificationError, match="no raw reference"):
            amp.amplify(_draw(), Reference(mean=126.0, se=0.6))


# ---------------------------------------------------------------------------
# The config field
# ---------------------------------------------------------------------------

_INSTANCES = {"dragonfly": {"type": "quantum_grpc"}, "local": {"type": "system"}}


class TestReferenceField:
    def test_default_is_ideal_everywhere(self) -> None:
        assert _config().reference == "ideal"
        for source in ("system", "mock_uniform", "quantum_grpc"):
            assert _config(entropy_source_type=source).reference == "ideal"
        # ideal is allowed with any mode, amplifier and calibration.
        _config(
            entropy_source_type="quantum_grpc",
            conditioning_mode="aes128",
            reference="ideal",
        )
        _config(signal_amplifier_type="ecdf", reference="ideal", population_mean=126.0)

    @pytest.mark.parametrize("reference", ["frozen", "sliding"])
    def test_accepted_on_a_raw_grpc_source(self, reference: str) -> None:
        assert _config(entropy_source_type="quantum_grpc", reference=reference).reference == (
            reference
        )
        named = _config(
            entropy_source_instances=_INSTANCES,
            entropy_source_type="dragonfly",
            reference=reference,
        )
        assert named.reference == reference

    def test_an_unknown_value_is_refused(self) -> None:
        with pytest.raises(ConfigValidationError, match="ideal, frozen, sliding"):
            _config(entropy_source_type="quantum_grpc", reference="adaptive")

    @pytest.mark.parametrize(
        ("override", "match"),
        [
            ({"conditioning_mode": "aes128"}, "raw draws only"),
            ({"entropy_source_type": "system"}, "gRPC entropy server"),
            ({"entropy_source_type": "local"}, "gRPC entropy server"),
            ({"signal_amplifier_type": "zscore_thought"}, "zscore_mean"),
            ({"signal_amplifier_type": "ecdf"}, "zscore_mean"),
            ({"signal_amplifier_type": "server"}, "zscore_mean"),
            ({"zscore_calibration_samples": 10}, "zscore_calibration_samples=0"),
            ({"population_mean": 126.0}, "population_mean"),
            ({"population_std": 70.0}, "population_std"),
        ],
    )
    @pytest.mark.parametrize("reference", ["frozen", "sliding"])
    def test_refusals(self, reference: str, override: dict[str, Any], match: str) -> None:
        kwargs: dict[str, Any] = {
            "entropy_source_instances": _INSTANCES,
            "entropy_source_type": "quantum_grpc",
            "reference": reference,
            **override,
        }
        with pytest.raises(ConfigValidationError, match=match):
            _config(**kwargs)

    @pytest.mark.parametrize("reference", ["frozen", "sliding"])
    def test_a_client_may_pin_the_default_deviation_with_a_reference(self, reference: str) -> None:
        """A harness pins ``qr_population_std`` on every arm, the raw ones too.

        The digits a client sends are the default's own, so the request is the
        default and a server reference still replaces the baseline alone. The
        former default is another baseline and is refused.
        """
        base = _config(entropy_source_type="quantum_grpc")
        pinned = resolve_config(
            base, {"qr_reference": reference, "qr_population_std": 73.90027063549903}
        )
        assert pinned.reference == reference
        with pytest.raises(ConfigValidationError, match="population_std"):
            resolve_config(
                base, {"qr_reference": reference, "qr_population_std": 73.61215932167728}
            )

    def test_per_request_key(self) -> None:
        base = _config(entropy_source_type="quantum_grpc")
        assert resolve_config(base, {"qr_reference": "sliding"}).reference == "sliding"
        with pytest.raises(ConfigValidationError, match="raw draws only"):
            resolve_config(base, {"qr_reference": "frozen", "qr_conditioning_mode": "aes128"})
        with pytest.raises(ConfigValidationError, match="gRPC entropy server"):
            resolve_config(_config(), {"qr_reference": "frozen"})
