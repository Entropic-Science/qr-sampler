"""No test writes the engine's status, performance or freeze files.

Unset, each of these paths is a fixed name under the system's temp folder:
the one a live engine on the same machine reads and writes. The suite is run
on such machines (the contract tests need the box's vLLM), so ``conftest.py``
places all four inside a temp folder of the test's own.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from qr_sampler.engines.vllm.freeze import FreezeWriter, ParkedReplies, freeze_dir
from qr_sampler.telemetry import status_file
from tests.conftest import ENGINE_STATE_ENV


def _resolved() -> dict[str, Path]:
    paths = {
        "QR_ENTROPY_STATUS_FILE": status_file.status_file_path(),
        "QR_SAMPLER_PERF_FILE": status_file.perf_file_path(),
        "QR_SAMPLER_FREEZE_FILE": status_file.freeze_file_path(),
        "QR_SAMPLER_ENGINE_FILE": status_file.engine_file_path(),
        "QR_FREEZE_DIR": freeze_dir(),
    }
    assert all(path is not None for path in paths.values())
    return {name: Path(str(path)) for name, path in paths.items()}


def test_the_fixture_names_every_path_the_engine_writes() -> None:
    assert set(_resolved()) == set(ENGINE_STATE_ENV)


def test_no_path_is_the_engines_default(engine_state_dir: Path) -> None:
    system_tmp = Path(tempfile.gettempdir())
    for name, path in _resolved().items():
        assert path != system_tmp / ENGINE_STATE_ENV[name], name
        assert path.parent == engine_state_dir, name


def test_writers_built_without_a_path_stay_in_that_folder(
    engine_state_dir: Path, tmp_path: Path
) -> None:
    """A FreezeWriter clears its folder when it starts: never a live engine's."""
    assert FreezeWriter().directory == engine_state_dir / ENGINE_STATE_ENV["QR_FREEZE_DIR"]
    assert ParkedReplies().directory == engine_state_dir / ENGINE_STATE_ENV["QR_FREEZE_DIR"]
    assert status_file.write_entropy_status({"fallback_count": 0}) is True
    assert status_file.write_perf_status({"tokens": 1}) is True
    assert status_file.write_freeze_status(interactive_active=False, research_frozen=0) is True
    assert status_file.write_engine_info({"max_num_seqs": 16}) is True
    written = {entry for entry in os.listdir(engine_state_dir) if entry.endswith(".json")}
    assert written == {
        ENGINE_STATE_ENV["QR_ENTROPY_STATUS_FILE"],
        ENGINE_STATE_ENV["QR_SAMPLER_PERF_FILE"],
        ENGINE_STATE_ENV["QR_SAMPLER_FREEZE_FILE"],
        ENGINE_STATE_ENV["QR_SAMPLER_ENGINE_FILE"],
    }
    # Tests look into their own folder: nothing of the engine's lands there.
    assert os.listdir(tmp_path) == []
