"""Passive ``/health/entropy`` route for a bare ``vllm serve`` host.

The retired Modal deployment answered ``GET /health/entropy`` from a custom
serving wrapper; a bare-metal ``vllm serve`` (the qr-server shared-engine
profile) has no such route, so every downstream health consumer — the OWUI
setup guard, the ``/api/qr-status`` chip, and the comparison Pipe's
no-silent-PRNG banner — went blind (404 = "unknown", fail-open: no false
banner, but no banner on a *real* degrade either).

This module restores the route as a stock-vLLM **ASGI middleware**, wired
with zero code changes to vLLM itself::

    vllm serve ... --middleware qr_sampler.engines.vllm.health.entropy_health_middleware

vLLM resolves the value by ``rsplit(".", 1)`` (``module.callable`` — NOT
``module:callable``) and, because :func:`entropy_health_middleware` is a
coroutine function, applies it via ``app.middleware("http")``.

**Passive by design.** vLLM runs the sampler in a separate EngineCore
process; module globals do not cross that boundary. The middleware therefore
answers exclusively from the cross-process status files that
``FallbackEntropySource`` (entropy state) and the perf aggregator already
write (``qr_sampler.telemetry.status_file`` — the file-IPC bridge). It never
opens a gRPC channel or touches the QRNG: a health probe must be O(one file
read) and must not add per-probe load to the entropy daemon.

Payload contract (shape consumed by the OWUI-side readers):

* ``rpc_ok``   — ``True`` when the quantum leg is healthy, ``False`` during a
  labelled-fallback window, ``None`` when no status is available yet (the
  sampler has not drawn since engine start, or telemetry is disabled).
* ``tcp_ok``   — ``True`` iff a status snapshot exists (the engine-side
  sampler is alive and publishing).
* ``summary``  — one human-readable line for logs/operators.
* ``fallback_count`` / ``last_source_used`` / ``primary_name`` — lifted from
  the status snapshot (the Pipe compares ``fallback_count`` across a request
  boundary).
* ``sampler``  — ``{"currently_degraded": bool, "age_s": float}`` — the
  iter-53 degraded-window block the Pipe/Filter banner logic keys on.
* ``gate``     — coherence-gate snapshot (``gate_open`` / ``gate_boost`` /
  ``coherence_valid``) when the writer has published one.
* ``perf``     — the rolling per-stage sampling-cost aggregate, when present.
* ``sampler_version`` / ``token_log_version`` — the installed qr-sampler and
  the layout version of the token logs it writes
  (:data:`~qr_sampler.logging.token_log.TOKEN_LOG_VERSION`). Always present:
  they are facts about the code that answers, not about the status file.
* ``entropy_server`` — ``{"api_level": int, "version": str}`` as the default
  lane's entropy server reported them in its latest answer, or ``None`` before
  its first answer since the engine started. ``version`` is ``""`` from a
  server older than the field. With the two keys above this is what a client
  records to say which sampler and which entropy server it ran against.
* ``engine`` — ``{"max_num_seqs": int, "scheduling_policy": str, "freeze":
  bool}``: how many replies the engine runs at once, how it orders the
  requests that wait, and whether it runs the YieldingScheduler, as the
  sampler found them in the engine's config when it was built. ``None``
  before a sampler has written them. A client that keeps a fixed number of
  replies in flight checks against it that the engine leaves slots for
  people.
* ``interactive_active`` — ``True`` while an interactive request is running
  or waiting and research yields to it, ``False`` when none is, ``None`` when
  the engine does not run the YieldingScheduler (no ``--scheduler-cls``) or
  its state is older than :data:`FREEZE_STALE_AFTER_S`.
* ``research_frozen`` — how many research requests the scheduler holds back
  (frozen between two tokens, or not yet started); ``0`` whenever
  ``interactive_active`` is not ``True``. A client whose research stream has
  gone quiet keeps waiting while this is above zero.
"""

from __future__ import annotations

import time
from typing import Any

from qr_sampler.logging.token_log import TOKEN_LOG_VERSION
from qr_sampler.telemetry.status_file import (
    read_engine_info,
    read_entropy_status,
    read_freeze_status,
    read_perf_status,
)
from qr_sampler.version import __version__

#: Path served by the middleware; everything else passes straight through.
HEALTH_PATH = "/health/entropy"

#: Age beyond which the snapshot is flagged stale in the summary. The status
#: file refreshes on every state transition and at ≥1 write/s during draws,
#: so a very old snapshot just means "no draws lately" — still honest data,
#: but worth surfacing to a human reading the summary.
STALE_AFTER_S: float = 900.0

#: Age beyond which the scheduler's freeze state is not believed. While a
#: freeze is on, the scheduler rewrites it at least every 5 s
#: (``scheduler.HEARTBEAT_S``); an older one is from an engine that has gone.
FREEZE_STALE_AFTER_S: float = 30.0


def freeze_fields(now: float) -> dict[str, Any]:
    """``interactive_active`` and ``research_frozen`` from the freeze status."""
    status = read_freeze_status()
    updated_at = status.get("updated_at") if isinstance(status, dict) else None
    if not isinstance(status, dict) or not isinstance(updated_at, (int, float)):
        return {"interactive_active": None, "research_frozen": 0}
    if now - float(updated_at) > FREEZE_STALE_AFTER_S:
        return {"interactive_active": None, "research_frozen": 0}
    active = status.get("interactive_active") is True
    frozen = status.get("research_frozen")
    count = frozen if isinstance(frozen, int) and not isinstance(frozen, bool) else 0
    return {"interactive_active": active, "research_frozen": max(0, count) if active else 0}


def engine_fields() -> dict[str, Any]:
    """``engine``: the engine's slots, queue policy and freeze, or ``None``.

    Only values of the expected kind are passed on, so a client can rely on
    an integer, a string and a boolean, or ``None`` for one not known.
    """
    info = read_engine_info()
    if not isinstance(info, dict):
        return {"engine": None}
    slots = info.get("max_num_seqs")
    policy = info.get("scheduling_policy")
    return {
        "engine": {
            "max_num_seqs": (
                slots if isinstance(slots, int) and not isinstance(slots, bool) else None
            ),
            "scheduling_policy": policy if isinstance(policy, str) else None,
            "freeze": info.get("freeze") is True,
        }
    }


def component_fields(status: Any) -> dict[str, Any]:
    """``sampler_version``, ``token_log_version`` and ``entropy_server``.

    The first two are constants of the installed package. The server's level
    and version come from the status file. A level of 0 with no version is
    what the file holds before the default lane's server has answered, and
    is reported as ``None``: not known. A server older than the draw context
    looks the same, and for a client that needs the level the difference
    does not matter.
    """
    server: dict[str, Any] | None = None
    if isinstance(status, dict):
        level = status.get("server_api_level")
        version = status.get("server_version")
        level = level if isinstance(level, int) and not isinstance(level, bool) else 0
        version = version if isinstance(version, str) else ""
        if level or version:
            server = {"api_level": level, "version": version}
    return {
        "sampler_version": __version__,
        "token_log_version": TOKEN_LOG_VERSION,
        "entropy_server": server,
    }


def build_entropy_health_payload(now: float | None = None) -> dict[str, Any]:
    """Compose the ``/health/entropy`` JSON body from the status files.

    Pure and side-effect-free beyond the two file reads; ``now`` is
    injectable for tests. Never raises: an absent/unreadable status file
    degrades to the ``rpc_ok: None`` "unknown" shape (readers treat that as
    fail-open, exactly like the historical 404).
    """
    if now is None:
        now = time.time()

    status = read_entropy_status()
    perf = read_perf_status()
    freeze = {**freeze_fields(now), **component_fields(status), **engine_fields()}

    if not isinstance(status, dict):
        return {
            "tcp_ok": False,
            "rpc_ok": None,
            "summary": (
                "no entropy status yet: the sampler has not drawn since engine "
                "start (or status-file telemetry is disabled)"
            ),
            "fallback_count": None,
            "last_source_used": None,
            "primary_name": None,
            "sampler": None,
            "updated_at": None,
            "age_s": None,
            "perf": perf,
            **freeze,
        }

    updated_at = status.get("updated_at")
    age_s: float | None = None
    if isinstance(updated_at, (int, float)):
        age_s = max(0.0, now - float(updated_at))

    degraded = bool(status.get("currently_degraded"))
    fallback_count = status.get("fallback_count")
    last_source = status.get("last_source_used")
    primary_name = status.get("primary_name")
    fallback_name = status.get("fallback_name") or "system"

    if degraded:
        summary = (
            f"quantum entropy DEGRADED — serving labelled '{fallback_name}' "
            f"(fallbacks={fallback_count}, last_source={last_source})"
        )
    else:
        summary = f"quantum entropy ok (last_source={last_source}, fallbacks={fallback_count})"
    if age_s is not None and age_s > STALE_AFTER_S:
        summary += f" [snapshot {age_s:.0f}s old — no recent draws]"

    payload: dict[str, Any] = {
        "tcp_ok": True,
        "rpc_ok": not degraded,
        "summary": summary,
        "fallback_count": fallback_count,
        "last_source_used": last_source,
        "primary_name": primary_name,
        "sampler": {"currently_degraded": degraded, "age_s": age_s},
        "updated_at": updated_at,
        "age_s": age_s,
        "perf": perf,
        **freeze,
    }

    # Coherence-gate block: present only when the gate writer has published.
    if "gate_open" in status:
        payload["gate"] = {
            "gate_open": bool(status.get("gate_open")),
            "gate_boost": status.get("gate_boost"),
            "coherence_valid": status.get("coherence_valid"),
        }

    return payload


async def entropy_health_middleware(request: Any, call_next: Any) -> Any:
    """ASGI http middleware: answer ``GET /health/entropy``, pass the rest.

    Wired via ``vllm serve --middleware
    qr_sampler.engines.vllm.health.entropy_health_middleware``. Only the
    exact health path is intercepted; every other request flows to vLLM
    unchanged. The starlette import is deferred so importing this module
    never requires a serving stack (qr-sampler itself does not depend on
    starlette; the vLLM host always provides it).
    """
    if request.url.path == HEALTH_PATH and request.method in ("GET", "HEAD"):
        from starlette.responses import JSONResponse

        return JSONResponse(build_entropy_health_payload())
    return await call_next(request)
