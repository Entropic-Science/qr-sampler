"""Tests for the passive ``/health/entropy`` middleware (qr-server profile).

The middleware restores the health route a bare ``vllm serve`` lacks, answering
exclusively from the cross-process status files (file IPC — never a live gRPC
probe). Payload contract is consumed by three OWUI-side readers: the setup
guard (``rpc_ok``/``tcp_ok``/``summary``), the ``/api/qr-status`` chip
(boolean ``rpc_ok`` authoritative), and the comparison Pipe's no-silent-PRNG
banner (``fallback_count`` + ``sampler.currently_degraded``/``age_s``).
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest

from qr_sampler.engines.vllm.health import (
    HEALTH_PATH,
    STALE_AFTER_S,
    build_entropy_health_payload,
    entropy_health_middleware,
)
from qr_sampler.entropy.fallback import FallbackEntropySource


class _FixedBytesSource:
    """Minimal always-healthy EntropySource stand-in."""

    def __init__(self, name: str = "system") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def get_random_bytes(self, n: int) -> bytes:
        return b"\xbb" * n

    def close(self) -> None:  # pragma: no cover - trivial
        pass

    def warmup(self) -> None:  # pragma: no cover - trivial
        pass


@pytest.fixture()
def status_path(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    path = tmp_path / "qr_entropy_status.json"
    monkeypatch.setenv("QR_ENTROPY_STATUS_FILE", str(path))
    # Point the perf channel at the same tmpdir so a developer-machine
    # leftover perf file can never leak into assertions.
    monkeypatch.setenv("QR_SAMPLER_PERF_FILE", str(tmp_path / "perf.json"))
    monkeypatch.setenv("QR_SAMPLER_FREEZE_FILE", str(tmp_path / "freeze.json"))
    return path


def _write_status(path: Any, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


class TestBuildPayload:
    def test_no_status_file_is_unknown_not_error(self, status_path: Any) -> None:
        payload = build_entropy_health_payload()
        assert payload["rpc_ok"] is None
        assert payload["tcp_ok"] is False
        assert payload["fallback_count"] is None
        assert payload["sampler"] is None
        assert "no entropy status yet" in payload["summary"]

    def test_healthy_snapshot(self, status_path: Any) -> None:
        _write_status(
            status_path,
            {
                "primary_name": "quantum_grpc",
                "fallback_name": "system",
                "last_source_used": "quantum_grpc",
                "fallback_count": 3,
                "currently_degraded": False,
                "updated_at": 1_000.0,
            },
        )
        payload = build_entropy_health_payload(now=1_005.0)
        assert payload["rpc_ok"] is True
        assert payload["tcp_ok"] is True
        assert payload["fallback_count"] == 3
        assert payload["last_source_used"] == "quantum_grpc"
        assert payload["primary_name"] == "quantum_grpc"
        assert payload["sampler"] == {"currently_degraded": False, "age_s": 5.0}
        assert "ok" in payload["summary"]
        assert "gate" not in payload  # no gate keys published

    def test_degraded_snapshot(self, status_path: Any) -> None:
        _write_status(
            status_path,
            {
                "primary_name": "quantum_grpc",
                "fallback_name": "system",
                "last_source_used": "system",
                "fallback_count": 42,
                "currently_degraded": True,
                "updated_at": 2_000.0,
            },
        )
        payload = build_entropy_health_payload(now=2_001.0)
        assert payload["rpc_ok"] is False
        assert payload["sampler"]["currently_degraded"] is True
        assert payload["sampler"]["age_s"] == 1.0
        assert "DEGRADED" in payload["summary"]
        assert "'system'" in payload["summary"]

    def test_stale_snapshot_flagged_in_summary(self, status_path: Any) -> None:
        _write_status(
            status_path,
            {
                "currently_degraded": False,
                "fallback_count": 0,
                "updated_at": 0.0,
            },
        )
        payload = build_entropy_health_payload(now=STALE_AFTER_S + 100.0)
        assert payload["rpc_ok"] is True  # staleness is surfaced, not conflated
        assert "old" in payload["summary"]

    def test_gate_block_included_when_published(self, status_path: Any) -> None:
        _write_status(
            status_path,
            {
                "currently_degraded": False,
                "updated_at": 10.0,
                "gate_open": True,
                "gate_boost": 0.25,
                "coherence_valid": True,
            },
        )
        payload = build_entropy_health_payload(now=11.0)
        assert payload["gate"] == {
            "gate_open": True,
            "gate_boost": 0.25,
            "coherence_valid": True,
        }


class _FakeURL:
    def __init__(self, path: str) -> None:
        self.path = path


class _FakeRequest:
    def __init__(self, path: str, method: str = "GET") -> None:
        self.url = _FakeURL(path)
        self.method = method


class TestMiddleware:
    def test_health_path_answers_json_200(self, status_path: Any) -> None:
        _write_status(
            status_path,
            {"currently_degraded": False, "fallback_count": 0, "updated_at": 5.0},
        )

        async def _boom(_request: Any) -> Any:  # pragma: no cover - must not run
            raise AssertionError("call_next must not be reached for the health path")

        response = asyncio.run(entropy_health_middleware(_FakeRequest(HEALTH_PATH), _boom))
        assert response.status_code == 200
        body = json.loads(bytes(response.body))
        assert body["rpc_ok"] is True
        assert body["tcp_ok"] is True

    def test_other_paths_pass_through(self, status_path: Any) -> None:
        sentinel = object()
        seen: list[Any] = []

        async def _next(request: Any) -> Any:
            seen.append(request.url.path)
            return sentinel

        result = asyncio.run(
            entropy_health_middleware(_FakeRequest("/v1/chat/completions", "POST"), _next)
        )
        assert result is sentinel
        assert seen == ["/v1/chat/completions"]

    def test_non_get_on_health_path_passes_through(self, status_path: Any) -> None:
        sentinel = object()

        async def _next(_request: Any) -> Any:
            return sentinel

        result = asyncio.run(entropy_health_middleware(_FakeRequest(HEALTH_PATH, "POST"), _next))
        assert result is sentinel


class TestSharedFileCrossTalk:
    """Regression pin for the qr-server shared-status-file design.

    A per-request ``qr_entropy_source_type=system`` draw runs on the
    pre-init **system-primary** pipeline, whose wrapper never receives
    ``enable_status_publishing()`` (only the default/quantum pipeline owns
    the file — ``VLLMAdapter.__init__``). A deliberate PRNG-lane request
    must therefore never flip the shared file to degraded nor inflate its
    ``fallback_count`` — confirmed live on qr-server (2026-07-10) and pinned
    here at the wrapper level.
    """

    def test_system_lane_draws_do_not_clobber_quantum_status(self, status_path: Any) -> None:
        quantum = FallbackEntropySource(
            _FixedBytesSource("quantum_grpc"), _FixedBytesSource("system")
        )
        quantum.enable_status_publishing()

        system_lane = FallbackEntropySource(
            _FixedBytesSource("system"), _FixedBytesSource("system")
        )
        system_lane.get_random_bytes(64)  # deliberate PRNG-lane draw

        payload = build_entropy_health_payload()
        assert payload["rpc_ok"] is True
        assert payload["primary_name"] == "quantum_grpc"
        assert payload["fallback_count"] == 0
        assert payload["sampler"]["currently_degraded"] is False


class TestComponentFields:
    """What a client records to say which sampler and entropy server it ran against."""

    def test_the_samplers_own_versions_need_no_status_file(self, status_path: Any) -> None:
        import qr_sampler
        from qr_sampler.logging.token_log import TOKEN_LOG_VERSION

        payload = build_entropy_health_payload()
        assert payload["rpc_ok"] is None  # no status yet
        assert payload["sampler_version"] == qr_sampler.__version__ != ""
        assert payload["token_log_version"] == TOKEN_LOG_VERSION
        assert payload["entropy_server"] is None

    def test_the_server_is_unknown_until_it_has_answered(self, status_path: Any) -> None:
        _write_status(
            status_path,
            {"primary_name": "quantum_grpc", "server_api_level": 0, "server_version": ""},
        )
        assert build_entropy_health_payload()["entropy_server"] is None

    def test_the_servers_level_and_version(self, status_path: Any) -> None:
        _write_status(
            status_path,
            {"primary_name": "quantum_grpc", "server_api_level": 2, "server_version": "1.1.0"},
        )
        payload = build_entropy_health_payload()
        assert payload["entropy_server"] == {"api_level": 2, "version": "1.1.0"}

    def test_a_server_older_than_the_version_field(self, status_path: Any) -> None:
        _write_status(status_path, {"primary_name": "quantum_grpc", "server_api_level": 2})
        payload = build_entropy_health_payload()
        assert payload["entropy_server"] == {"api_level": 2, "version": ""}

    def test_a_status_file_with_wrong_types_is_not_believed(self, status_path: Any) -> None:
        _write_status(status_path, {"server_api_level": "2", "server_version": 7})
        assert build_entropy_health_payload()["entropy_server"] is None

    def test_what_the_wrapper_publishes_is_what_health_reports(self, status_path: Any) -> None:
        class _Served(_FixedBytesSource):
            server_api_level = 2
            server_version = "1.1.0"

        source = FallbackEntropySource(_Served("quantum_grpc"), _FixedBytesSource("system"))
        source.enable_status_publishing()
        payload = build_entropy_health_payload()
        assert payload["entropy_server"] == {"api_level": 2, "version": "1.1.0"}


class TestFreezeFields:
    """``interactive_active`` and ``research_frozen`` (spec 7.5)."""

    def test_without_the_scheduler(self, status_path: Any) -> None:
        payload = build_entropy_health_payload(now=1000.0)
        assert payload["interactive_active"] is None
        assert payload["research_frozen"] == 0

    def test_present_with_or_without_entropy_status(self, status_path: Any) -> None:
        from qr_sampler.telemetry.status_file import write_freeze_status

        write_freeze_status(interactive_active=True, research_frozen=3)
        now = time.time()
        payload = build_entropy_health_payload(now=now)
        assert payload["tcp_ok"] is False
        assert payload["interactive_active"] is True
        assert payload["research_frozen"] == 3

        _write_status(status_path, {"updated_at": now, "currently_degraded": False})
        payload = build_entropy_health_payload(now=now)
        assert payload["tcp_ok"] is True
        assert (payload["interactive_active"], payload["research_frozen"]) == (True, 3)

    def test_idle(self, status_path: Any) -> None:
        from qr_sampler.telemetry.status_file import write_freeze_status

        write_freeze_status(interactive_active=False, research_frozen=0)
        payload = build_entropy_health_payload(now=time.time())
        assert (payload["interactive_active"], payload["research_frozen"]) == (False, 0)

    def test_stale_state_is_not_believed(self, status_path: Any) -> None:
        from qr_sampler.engines.vllm.health import FREEZE_STALE_AFTER_S
        from qr_sampler.telemetry.status_file import write_freeze_status

        write_freeze_status(interactive_active=True, research_frozen=2)
        payload = build_entropy_health_payload(now=time.time() + FREEZE_STALE_AFTER_S + 1)
        assert (payload["interactive_active"], payload["research_frozen"]) == (None, 0)

    def test_scheduler_publishes_what_health_reads(self, status_path: Any, tmp_path: Any) -> None:
        from tests.test_engines.test_vllm_scheduler import _interactive, _research, _scheduler

        sched = _scheduler(tmp_path / "freeze")
        sched.waiting.append(_research("a"))
        sched.schedule()
        sched.waiting.append(_interactive("i"))
        sched.schedule()
        payload = build_entropy_health_payload(now=time.time())
        assert (payload["interactive_active"], payload["research_frozen"]) == (True, 1)


class TestEngineBlock:
    """``engine``: the slots, the queue policy and the freeze, for clients that count on them."""

    def test_none_before_a_sampler_has_written_it(self, status_path: Any) -> None:
        assert build_entropy_health_payload()["engine"] is None
        _write_status(status_path, {"currently_degraded": False, "updated_at": 1.0})
        assert build_entropy_health_payload()["engine"] is None

    def test_what_the_sampler_wrote_is_served(self, status_path: Any) -> None:
        from qr_sampler.telemetry.status_file import write_engine_info

        write_engine_info({"max_num_seqs": 16, "scheduling_policy": "priority", "freeze": False})
        expected = {"max_num_seqs": 16, "scheduling_policy": "priority", "freeze": False}
        assert build_entropy_health_payload()["engine"] == expected
        # With and without an entropy status: the block does not depend on it.
        _write_status(status_path, {"currently_degraded": False, "updated_at": 1.0})
        assert build_entropy_health_payload()["engine"] == expected

    def test_a_value_of_the_wrong_kind_is_not_passed_on(self, status_path: Any) -> None:
        from qr_sampler.telemetry.status_file import write_engine_info

        write_engine_info({"max_num_seqs": "many", "scheduling_policy": 3, "freeze": "yes"})
        assert build_entropy_health_payload()["engine"] == {
            "max_num_seqs": None,
            "scheduling_policy": None,
            "freeze": False,
        }
