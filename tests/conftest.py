"""Shared test fixtures for qr-sampler tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from qr_sampler.config import QRSamplerConfig

if TYPE_CHECKING:
    from pathlib import Path

#: The files and the folder the engine writes while it runs, by the variable
#: that places each. Unset, each lands at a fixed path under the system's temp
#: folder, which is the path a live engine on the same machine uses.
ENGINE_STATE_ENV: dict[str, str] = {
    "QR_ENTROPY_STATUS_FILE": "qr_entropy_status.json",
    "QR_SAMPLER_PERF_FILE": "qr_sampler_perf_status.json",
    "QR_SAMPLER_FREEZE_FILE": "qr_sampler_freeze_status.json",
    "QR_SAMPLER_ENGINE_FILE": "qr_sampler_engine_info.json",
    "QR_FREEZE_DIR": "qr_sampler_freeze",
}


@pytest.fixture(autouse=True)
def engine_state_dir(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Keep every test away from the files the engine writes while it runs.

    A test run on a machine that serves (the qr-server box) once replaced the
    live engine's status file with a fake source's. Each test gets every
    one of these paths inside a temp folder of their own (not ``tmp_path``, which tests
    inspect); a test that needs a path unset or elsewhere sets it itself.
    """
    folder = tmp_path_factory.mktemp("engine-state")
    for name, basename in ENGINE_STATE_ENV.items():
        monkeypatch.setenv(name, str(folder / basename))
    return folder


@pytest.fixture()
def default_config() -> QRSamplerConfig:
    """Return a QRSamplerConfig with all default values.

    Uses _env_file=None to prevent .env file interference in tests.
    """
    return QRSamplerConfig(_env_file=None)  # type: ignore[call-arg]


@pytest.fixture()
def sample_logits() -> np.ndarray:
    """Return a sample logits array for testing.

    Shape: (vocab_size=10,) with a clear probability structure:
    token 0 has the highest logit, token 9 the lowest.
    """
    return np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0])


@pytest.fixture()
def batch_logits() -> np.ndarray:
    """Return a batch of logits arrays for testing.

    Shape: (batch_size=3, vocab_size=10).
    """
    return np.array(
        [
            [5.0, 4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-1.0, -1.0, -1.0, -1.0, 10.0, -1.0, -1.0, -1.0, -1.0, -1.0],
        ]
    )
