"""The draw context: per-token facts from the adapter to the entropy server.

Pins spec sections 2.3-2.5, 6.1 and 8.3 on the qr-sampler side:

* every byte fetch of a gRPC source carries the reply id, the token index,
  the seed, the class, the reference and the card pin in the request message
  (checked on the decoded wire request of a fake server);
* the checks of 2.4: a seed needs ``keying == "seed"``, a pin needs
  ``device_id`` equal to it, a frozen or sliding reference needs
  ``ref_applied``; otherwise :class:`EntropyUnavailableError`, which the
  fallback wrapper turns into a labelled fallback token;
* a seed rides a gRPC source (``quantum_grpc`` or a named instance) as the
  control seed, and the server's keyed block equals the in-engine seeded
  source's block for the same seed and position (R58);
* ``end_of_reply`` goes out once, best effort, and only to a server that
  reported ``api_level >= 2``.
"""

from __future__ import annotations

import math
import time
from typing import Any

import pytest

from qr_sampler.config.conditioning import RAW
from qr_sampler.entropy.base import (
    EMPTY_BYTE_META,
    PLAIN_CONTEXT,
    ByteMeta,
    DrawContext,
    confirmation_problem,
)
from qr_sampler.entropy.fallback import FallbackEntropySource
from qr_sampler.entropy.named import InstanceNamedSource
from qr_sampler.entropy.seeded import SeededPrngSource
from qr_sampler.entropy.system import SystemEntropySource
from qr_sampler.exceptions import EntropyUnavailableError
from tests.test_entropy.qgrpc_util import (
    FakeEntropyServer,
    FakeServerBidiCall,
    make_mocked_source,
)

pytest.importorskip("grpc.aio", reason="grpcio not installed")

_SEED = 1234567890123


def _unary_source(server: FakeEntropyServer, **overrides: Any) -> Any:
    source, _ = make_mocked_source(
        unary_handle=server.unary_handle(), grpc_mode="unary", grpc_retry_count=0, **overrides
    )
    return source


def _bidi_source(server: FakeEntropyServer) -> Any:
    from unittest.mock import MagicMock

    stream_handle = MagicMock(side_effect=lambda *a, **k: FakeServerBidiCall(server))
    source, _ = make_mocked_source(
        stream_handle=stream_handle, grpc_mode="bidi_streaming", grpc_retry_count=0
    )
    return source


def _wait_for(predicate: Any, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


# ---------------------------------------------------------------------------
# The types
# ---------------------------------------------------------------------------


class TestDrawContextType:
    def test_default_is_plain_and_raw(self) -> None:
        assert PLAIN_CONTEXT.is_plain
        assert PLAIN_CONTEXT.conditioning is RAW
        assert not PLAIN_CONTEXT.needs_confirmation

    def test_at_moves_only_the_position(self) -> None:
        ctx = DrawContext(reply_id="r", seed=7, device="dragonfly-1")
        moved = ctx.at(17)
        assert moved.token_index == 17
        assert (moved.reply_id, moved.seed, moved.device) == ("r", 7, "dragonfly-1")
        assert ctx.token_index == 0

    @pytest.mark.parametrize(
        ("ctx", "needs"),
        [
            (DrawContext(seed=0), True),  # seed 0 is a seed
            (DrawContext(device="dragonfly-0"), True),
            (DrawContext(reference="frozen"), True),
            (DrawContext(reference="sliding"), True),
            (DrawContext(reference="ideal"), False),
            (DrawContext(reply_id="r", token_index=3, request_class="research"), False),
        ],
    )
    def test_needs_confirmation(self, ctx: DrawContext, needs: bool) -> None:
        assert ctx.needs_confirmation is needs


class TestConfirmationRules:
    """Spec 2.4, one row at a time."""

    def test_seed_needs_seed_keying(self) -> None:
        ctx = DrawContext(seed=1)
        assert confirmation_problem(ctx, ByteMeta(keying="seed")) is None
        for keying in ("", "reply", "nonce"):
            problem = confirmation_problem(ctx, ByteMeta(keying=keying))
            assert problem is not None and "keying" in problem

    def test_pin_needs_the_pinned_device(self) -> None:
        ctx = DrawContext(device="dragonfly-1")
        assert confirmation_problem(ctx, ByteMeta(device_id="dragonfly-1")) is None
        problem = confirmation_problem(ctx, ByteMeta(device_id="dragonfly-0"))
        assert problem is not None and "dragonfly-1" in problem
        assert confirmation_problem(ctx, EMPTY_BYTE_META) is not None

    def test_reference_needs_ref_applied_and_accepts_the_cold_start(self) -> None:
        assert confirmation_problem(DrawContext(reference="frozen"), EMPTY_BYTE_META) is not None
        assert confirmation_problem(DrawContext(reference="sliding"), EMPTY_BYTE_META) is not None
        # sliding asked, frozen applied: the cold start, accepted.
        cold = ByteMeta(ref_applied="frozen", ref_mean=125.2, ref_se=0.65)
        assert confirmation_problem(DrawContext(reference="sliding"), cold) is None
        assert confirmation_problem(DrawContext(reference="frozen"), cold) is None
        assert confirmation_problem(DrawContext(reference="ideal"), EMPTY_BYTE_META) is None

    def test_reference_must_be_the_one_asked_with_a_usable_scale(self) -> None:
        # frozen asked, sliding applied: not the cold start, refused.
        swapped = ByteMeta(ref_applied="sliding", ref_mean=125.2, ref_se=0.65)
        problem = confirmation_problem(DrawContext(reference="frozen"), swapped)
        assert problem is not None and "'sliding'" in problem
        # The mean and standard error set u: a zero or non-finite one is refused.
        for mean, se in ((125.2, 0.0), (125.2, -1.0), (125.2, math.nan), (math.inf, 0.65)):
            bad = ByteMeta(ref_applied="sliding", ref_mean=mean, ref_se=se)
            assert confirmation_problem(DrawContext(reference="sliding"), bad) is not None

    def test_plain_context_needs_nothing(self) -> None:
        assert confirmation_problem(PLAIN_CONTEXT, EMPTY_BYTE_META) is None


# ---------------------------------------------------------------------------
# The context reaches the request message
# ---------------------------------------------------------------------------


_FULL_CTX = DrawContext(
    reply_id="prng_a/self_referential_probe/p01/0",
    token_index=17,
    seed=_SEED,
    request_class="research",
    device="dragonfly-1",
)


class TestContextOnTheWire:
    @pytest.mark.parametrize("make", [_unary_source, _bidi_source])
    def test_every_field_reaches_the_server(self, make: Any) -> None:
        server = FakeEntropyServer(device_id="dragonfly-1")
        # The fake server keys a seeded request as a control (device
        # prng_uniform); a control does not serve a pin, so test the two
        # apart: here the seed, with no pin.
        source = make(server)
        try:
            ctx = DrawContext(
                reply_id=_FULL_CTX.reply_id,
                token_index=17,
                seed=_SEED,
                request_class="research",
            )
            data, meta = source.get_bytes(64, ctx)
        finally:
            source.close()
        req = server.requests[-1]
        assert req.bytes_needed == 64
        assert req.reply_id == "prng_a/self_referential_probe/p01/0"
        assert req.token_index == 17
        assert req.seed == _SEED and req.has_seed
        assert req.request_class == "research"
        assert req.device == "" and req.reference == "" and not req.end_of_reply
        assert meta.keying == "seed"
        assert meta.device_id == "prng_uniform"
        assert meta.api_level == 2
        assert len(data) == 64

    def test_pin_and_reference_reach_the_server(self) -> None:
        server = FakeEntropyServer()
        source = _unary_source(server)
        try:
            ctx = DrawContext(reply_id="r-1", token_index=3, device="dragonfly-1")
            _, meta = source.get_bytes(16, ctx)
            # A reference the fake server does not apply: refused, but sent.
            with pytest.raises(EntropyUnavailableError, match="reference"):
                source.get_bytes(16, DrawContext(reference="frozen"))
        finally:
            source.close()
        assert server.requests[0].device == "dragonfly-1"
        assert server.requests[0].reply_id == "r-1"
        assert server.requests[0].token_index == 3
        assert meta.device_id == "dragonfly-1"
        assert server.requests[1].reference == "frozen"

    def test_seed_zero_is_sent_as_a_seed(self) -> None:
        server = FakeEntropyServer()
        source = _unary_source(server)
        try:
            source.get_bytes(8, DrawContext(seed=0))
        finally:
            source.close()
        assert server.requests[-1].has_seed is True
        assert server.requests[-1].seed == 0

    def test_prefetch_carries_the_context(self) -> None:
        server = FakeEntropyServer()
        source = _unary_source(server)
        try:
            ctx = DrawContext(reply_id="r-2", token_index=5)
            ticket = source.prefetch_bytes(32, 99, ctx)
            assert ticket is not None
            data, meta = source.get_bytes(32, ctx, ticket)
        finally:
            source.close()
        assert len(server.requests) == 1  # the ticket was redeemed, no refetch
        assert server.requests[0].reply_id == "r-2"
        assert server.requests[0].token_index == 5
        assert server.requests[0].sequence_id == 99
        assert meta.device_id == "dragonfly-0" and len(data) == 32

    def test_plain_fetch_sends_only_the_byte_count(self) -> None:
        """A fetch without a context is byte-identical to the two-field request."""
        server = FakeEntropyServer()
        source = _unary_source(server)
        try:
            source.get_random_bytes(100)
            handle = source._channel.unary_method
            sent = handle.call_args.args[0]
        finally:
            source.close()
        assert sent == b"\x08\x64"


# ---------------------------------------------------------------------------
# The checks of 2.4 produce labelled fallbacks
# ---------------------------------------------------------------------------


def _fallback_over(server: FakeEntropyServer) -> tuple[FallbackEntropySource, Any]:
    grpc = _unary_source(server)
    return FallbackEntropySource(grpc, SystemEntropySource()), grpc


class TestChecksBecomeLabelledFallbacks:
    @pytest.mark.parametrize(
        ("server", "ctx"),
        [
            # A card ignores a seed and reports no keying.
            (FakeEntropyServer(honour_seed=False), DrawContext(seed=_SEED)),
            # A control keyed by the reply, not by the seed it was sent.
            (FakeEntropyServer(keying_override="reply"), DrawContext(seed=_SEED)),
            # An old server ignores the pin; another card served.
            (FakeEntropyServer(honour_pin=False), DrawContext(device="dragonfly-1")),
            # No reference was applied.
            (FakeEntropyServer(), DrawContext(reference="sliding")),
            # An old server (api_level 0) ignores all of it.
            (
                FakeEntropyServer(api_level=0, honour_seed=False, honour_pin=False),
                DrawContext(seed=1, device="dragonfly-0", reply_id="r"),
            ),
        ],
    )
    def test_missing_confirmation_falls_back_with_a_label(
        self, server: FakeEntropyServer, ctx: DrawContext
    ) -> None:
        wrapper, grpc = _fallback_over(server)
        try:
            data, meta = wrapper.get_bytes(64, ctx)
        finally:
            grpc.close()
        assert len(data) == 64
        assert meta == EMPTY_BYTE_META  # the fallback source reports nothing
        assert wrapper.last_source_used == "system"
        assert wrapper.fallback_count == 1
        assert len(server.requests) == 1  # refused, not retried

    def test_confirmed_draw_is_served_by_the_primary(self) -> None:
        server = FakeEntropyServer()
        wrapper, grpc = _fallback_over(server)
        try:
            _, meta = wrapper.get_bytes(64, DrawContext(seed=3, token_index=2))
        finally:
            grpc.close()
        assert wrapper.last_source_used == "quantum_grpc"
        assert meta.keying == "seed"

    def test_missing_confirmation_does_not_trip_the_breaker(self) -> None:
        server = FakeEntropyServer(honour_seed=False)
        source = _unary_source(server)
        try:
            for _ in range(10):
                with pytest.raises(EntropyUnavailableError, match="keying"):
                    source.get_bytes(8, DrawContext(seed=1))
            assert source.is_available
            assert source._breaker.consecutive_failures == 0
        finally:
            source.close()

    def test_source_without_a_server_refuses_what_it_cannot_confirm(self) -> None:
        system = SystemEntropySource()
        with pytest.raises(EntropyUnavailableError, match="cannot confirm"):
            system.get_bytes(8, DrawContext(seed=1))
        with pytest.raises(EntropyUnavailableError, match="cannot confirm"):
            system.get_bytes(8, DrawContext(device="dragonfly-0"))
        assert system.prefetch_bytes(8, 1, DrawContext(seed=1)) is None
        data, meta = system.get_bytes(8, DrawContext(reply_id="r", token_index=4))
        assert len(data) == 8 and meta == EMPTY_BYTE_META


# ---------------------------------------------------------------------------
# A seed on a named gRPC instance; the same block as the in-engine source
# ---------------------------------------------------------------------------


class TestSeedOnANamedInstance:
    def test_named_instance_forwards_the_seed_and_matches_the_engine_block(self) -> None:
        server = FakeEntropyServer()
        named = InstanceNamedSource(_unary_source(server), "qbert_prng_uniform")
        try:
            blocks = []
            for position in (0, 1, 17):
                data, meta = named.get_bytes(4800, DrawContext(seed=_SEED, token_index=position))
                assert meta.keying == "seed"
                blocks.append(data)
        finally:
            named.close()
        engine = SeededPrngSource(seed=_SEED)
        for position, block in zip((0, 1, 17), blocks, strict=True):
            engine.set_step(position)
            assert engine.get_random_bytes(4800) == block
        assert [r.token_index for r in server.requests] == [0, 1, 17]
        assert all(r.has_seed and r.seed == _SEED for r in server.requests)

    def test_named_instance_forwards_prefetch_and_release(self) -> None:
        server = FakeEntropyServer()
        named = InstanceNamedSource(_unary_source(server), "qbert_prng_uniform")
        try:
            ticket = named.prefetch_bytes(8, 5, DrawContext(reply_id="r"))
            assert ticket is not None
            named.get_bytes(8, DrawContext(reply_id="r"), ticket)
            assert named.release_reply(DrawContext(reply_id="r")) is True
            assert _wait_for(lambda: any(r.end_of_reply for r in server.requests))
        finally:
            named.close()


# ---------------------------------------------------------------------------
# end_of_reply
# ---------------------------------------------------------------------------


class TestEndOfReply:
    def test_not_sent_before_the_server_reported_its_level(self) -> None:
        server = FakeEntropyServer()
        source = _unary_source(server)
        try:
            assert source.server_api_level == 0
            assert source.release_reply(DrawContext(reply_id="r")) is False
        finally:
            source.close()
        assert server.requests == []

    def test_never_sent_to_an_old_server(self) -> None:
        server = FakeEntropyServer(api_level=0)
        source = _unary_source(server)
        try:
            source.get_bytes(8, DrawContext(reply_id="r"))
            assert source.release_reply(DrawContext(reply_id="r")) is False
            time.sleep(0.05)
        finally:
            source.close()
        assert not any(r.end_of_reply for r in server.requests)

    def test_not_sent_without_a_reply_id(self) -> None:
        server = FakeEntropyServer()
        source = _unary_source(server)
        try:
            source.get_bytes(8, PLAIN_CONTEXT)
            assert source.release_reply(PLAIN_CONTEXT) is False
        finally:
            source.close()

    @pytest.mark.parametrize("make", [_unary_source, _bidi_source])
    def test_sent_once_to_a_level_two_server(self, make: Any) -> None:
        server = FakeEntropyServer()
        source = make(server)
        try:
            assert (source.server_api_level, source.server_version) == (0, "")  # not heard yet
            _, meta = source.get_bytes(8, DrawContext(reply_id="r-9", request_class="research"))
            assert source.server_api_level == 2
            # The server names its version with every answer; the source keeps the latest.
            assert source.server_version == meta.server_version == "9.9.9"
            assert source.release_reply(DrawContext(reply_id="r-9")) is True
            assert _wait_for(lambda: any(r.end_of_reply for r in server.requests))
            # The stream keeps serving after the empty answer.
            data, _ = source.get_bytes(8, DrawContext(reply_id="r-10"))
            assert len(data) == 8
        finally:
            source.close()
        releases = [r for r in server.requests if r.end_of_reply]
        assert len(releases) == 1
        assert releases[0].reply_id == "r-9"
        assert releases[0].bytes_needed == 0
        assert releases[0].sequence_id != 0

    def test_fallback_wrapper_forwards_and_swallows(self) -> None:
        class _Boom(SystemEntropySource):
            def release_reply(self, ctx: DrawContext) -> bool:
                raise RuntimeError("boom")

        assert (
            FallbackEntropySource(_Boom(), SystemEntropySource()).release_reply(
                DrawContext(reply_id="r")
            )
            is False
        )
        assert SystemEntropySource().release_reply(DrawContext(reply_id="r")) is False
