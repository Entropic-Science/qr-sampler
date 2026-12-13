"""A person's request goes first without a freeze: what stock vLLM does for it.

The qr-server box gives the engine more slots (``--max-num-seqs``) than a
study has streams, so a person's request starts at once in a spare slot. When
the spare slots are taken, the next request waits until a reply ends and takes
that slot before research does. Nothing of qr-sampler does this: it is vLLM's
own priority queue (``--scheduling-policy priority``) and the ``priority``
each client sends, lower for a person than for research. These tests pin the
behaviour the deployment counts on, on vLLM's real scheduler (no model, no
GPU), with four steps out at once as on the box:

* with a spare slot a person starts in the next step, and the study's replies
  neither give way nor wait;
* a freed slot goes to the waiting request with the lowest ``priority``,
  whatever arrived first;
* with equal priorities it goes to the one that arrived first, which is why
  research must send a higher number than any interactive client;
* a running reply is never interrupted for a waiting one;
* the requests in flight never exceed the slots, so a chat replaces a research
  reply and never runs on top of them.

Skipped where vLLM is not installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

pytest.importorskip("vllm.v1.core.sched.scheduler")

from tests.test_engines.test_vllm_scheduler_real import (
    _assert_whole,
    _build,
    _config,
    _Engine,
    _request,
)

if TYPE_CHECKING:
    from pathlib import Path

#: The engine's slots in these tests (``max_num_seqs`` of the shared config).
_SLOTS = 4
#: What the box's clients send: the chat -100, the evals harness 100.
_CHAT_PRIORITY = -100
_RESEARCH_PRIORITY = 100


def _engine(model_dir: Path, num_blocks: int = 512) -> _Engine:
    """Stock vLLM as the box runs it: asynchronous, priority policy, no scheduler class."""
    config = _config(model_dir, asynchronous=True, policy="priority", scheduler_cls=None)
    scheduler = _build(config, num_blocks=num_blocks)
    assert type(scheduler).__name__ == "AsyncScheduler"
    return _Engine(scheduler)


def _research(rid: str, max_tokens: int = 40, priority: int = _RESEARCH_PRIORITY) -> Any:
    return _request(rid, research=True, max_tokens=max_tokens, priority=priority)


def _chat(rid: str, max_tokens: int = 6, priority: int = _CHAT_PRIORITY) -> Any:
    return _request(rid, research=False, max_tokens=max_tokens, priority=priority)


def _fill_the_slots(engine: _Engine, priority: int = _RESEARCH_PRIORITY) -> list[Any]:
    """Four research replies running; the first is short and ends first."""
    streams = [
        _research("short", max_tokens=8, priority=priority),
        *(_research(f"long{n}", priority=priority) for n in range(1, _SLOTS)),
    ]
    engine.add(*streams)
    engine.run(3)
    assert len(engine.scheduler.running) == _SLOTS
    return streams


def _admissions(engine: _Engine, waiting: list[Any]) -> list[tuple[str, set[str]]]:
    """Step until every waiting request runs: who was admitted, and who had ended by then."""
    scheduler = engine.scheduler
    admitted: list[tuple[str, set[str]]] = []
    seen: set[str] = set()
    for _ in range(400):
        output = engine.step()
        assert not output.preempted_req_ids
        assert len(scheduler.running) <= _SLOTS
        for request in waiting:
            rid = request.request_id
            if rid in output.num_scheduled_tokens and rid not in seen:
                seen.add(rid)
                ended = {
                    r for r in ("short", "long1", "long2", "long3") if r not in scheduler.requests
                }
                admitted.append((rid, ended))
        if len(seen) == len(waiting):
            break
    return admitted


class TestTheFirstFreeSlot:
    def test_it_goes_to_the_interactive_request_though_research_waited_longer(
        self, model_dir: Path
    ) -> None:
        engine = _engine(model_dir)
        streams = _fill_the_slots(engine)
        queued, chat = _research("queued"), _chat("chat")
        engine.add(queued, chat)

        admitted = _admissions(engine, [queued, chat])

        # The chat waits for the first reply that ends, and takes its slot.
        assert admitted[0] == ("chat", {"short"})
        assert admitted[1][0] == "queued"
        assert len(admitted[1][1]) >= 1
        engine.finish()
        for request in (*streams, queued, chat):
            _assert_whole(engine, request)
            assert request.num_preemptions == 0

    def test_with_equal_priorities_it_goes_to_whoever_arrived_first(self, model_dir: Path) -> None:
        """Why research sends a higher ``priority`` than any interactive client."""
        engine = _engine(model_dir)
        _fill_the_slots(engine, priority=0)
        queued, chat = _research("queued", priority=0), _chat("chat", priority=0)
        engine.add(queued, chat)

        admitted = _admissions(engine, [queued, chat])

        assert [rid for rid, _ in admitted] == ["queued", "chat"]

    def test_no_slot_is_free_while_every_research_reply_runs(self, model_dir: Path) -> None:
        engine = _engine(model_dir)
        streams = _fill_the_slots(engine)
        chat = _chat("chat")
        engine.add(chat)

        for _ in range(400):
            output = engine.step()
            assert not output.preempted_req_ids
            if "chat" in output.num_scheduled_tokens:
                break
            assert chat.num_output_tokens == 0

        # The slot it took is the one a finished reply left; the others still run.
        assert streams[0].is_finished()
        assert [stream.is_finished() for stream in streams[1:]] == [False] * (_SLOTS - 1)

    def test_a_request_that_waits_is_still_whole(self, model_dir: Path) -> None:
        """The research stream that lost its slot to the chat starts later, and that is all."""
        engine = _engine(model_dir)
        _fill_the_slots(engine)
        chat, displaced = _chat("chat", max_tokens=30), _research("displaced", max_tokens=10)
        engine.add(chat, displaced)
        engine.finish()
        _assert_whole(engine, chat)
        _assert_whole(engine, displaced)
        assert displaced.num_preemptions == 0


class TestWhenTheKvCacheIsFull:
    """vLLM preempts a running reply when it has no KV block left for another.

    Not a part of the slot rule: a thing the slots must be sized to avoid. A
    chat and a research reply of 220 tokens each need 28 blocks; there are 20.
    """

    @staticmethod
    def _run(model_dir: Path, depth: int) -> tuple[Any, Any, list[tuple[int, int]]]:
        engine = _engine(model_dir, num_blocks=20)
        engine.depth = depth
        chat = _chat("chat", max_tokens=200)
        research = _research("research", max_tokens=200)
        engine.add(research, chat)
        short_lists: list[tuple[int, int]] = []
        for _ in range(3000):
            if not engine.scheduler.has_unfinished_requests():
                break
            cached = engine.step().scheduled_cached_reqs
            for index, rid in enumerate(cached.req_ids):
                if rid in cached.resumed_req_ids:
                    held = len(cached.all_token_ids[rid]) - research.num_prompt_tokens
                    if cached.num_output_tokens[index] != held:
                        short_lists.append((cached.num_output_tokens[index], held))
        engine.drain()
        _assert_whole(engine, chat)
        return chat, research, short_lists

    @pytest.mark.parametrize("depth", [1, 2, 4])
    def test_it_is_the_research_reply_that_gives_way(self, model_dir: Path, depth: int) -> None:
        chat, research, _ = self._run(model_dir, depth)
        assert chat.num_preemptions == 0
        assert research.num_preemptions >= 1
        assert research.num_output_tokens == research.max_tokens

    def test_with_four_steps_out_the_reply_comes_back_before_its_tokens_have(
        self, model_dir: Path
    ) -> None:
        """Why a study must not reach this. vLLM adds the preempted reply again
        while tokens of earlier steps are still out, and tells the worker of
        more output tokens than the list it sends holds. With one or two steps
        out it does not. If this test fails, vLLM has closed the gap."""
        assert self._run(model_dir, depth=1)[2] == []
        assert self._run(model_dir, depth=2)[2] == []
        short_lists = self._run(model_dir, depth=4)[2]
        assert short_lists
        assert all(told > held for told, held in short_lists)


class TestSpareSlots:
    """The box keeps slots beyond the study's streams, so that a person starts at once.

    Here the engine has four slots and the study two streams: two are spare.
    The study is a client that keeps two replies in flight and sends the next
    when one ends, as the evals harness does.
    """

    _STREAMS = 2

    @staticmethod
    def _study(engine: _Engine, replies: int = 12) -> tuple[list[Any], Any]:
        """Two research replies running, and what sends the next when one ends."""
        sent: list[Any] = []

        def keep_streams_busy() -> None:
            in_flight = [r for r in sent if not r.is_finished()]
            while len(in_flight) < TestSpareSlots._STREAMS and len(sent) < replies:
                request = _research(f"r{len(sent)}", max_tokens=10)
                engine.add(request)
                sent.append(request)
                in_flight.append(request)

        keep_streams_busy()
        engine.run(3)
        return sent, keep_streams_busy

    def test_a_person_starts_in_the_next_step_and_no_reply_gives_way(self, model_dir: Path) -> None:
        engine = _engine(model_dir)
        sent, _ = self._study(engine)
        running_before = list(engine.scheduler.running)
        chat = _chat("chat")
        engine.add(chat)

        output = engine.step()

        assert "chat" in output.num_scheduled_tokens
        assert not output.preempted_req_ids
        assert [r for r in running_before if not r.is_finished()] == [
            r for r in engine.scheduler.running if r is not chat
        ]
        assert all(request.num_preemptions == 0 for request in sent)

    def test_the_study_keeps_every_stream_while_people_fit_in_the_spare_slots(
        self, model_dir: Path
    ) -> None:
        engine = _engine(model_dir)
        scheduler = engine.scheduler
        sent, keep_streams_busy = self._study(engine)
        chats = [_chat("chat1", max_tokens=25), _chat("chat2", max_tokens=25)]
        engine.add(*chats)
        waited: dict[str, int] = {}
        for _ in range(400):
            keep_streams_busy()
            output = engine.step()
            assert not output.preempted_req_ids
            for request in sent:
                rid = request.request_id
                started = rid in output.num_scheduled_tokens or request.num_computed_tokens > 0
                if not started and not request.is_finished():
                    waited[rid] = waited.get(rid, 0) + 1
            if len(sent) == 12 and not scheduler.has_unfinished_requests():
                break
        engine.drain()
        # No reply of the study waited for a slot, with two people on the engine.
        assert waited == {}
        assert len(sent) == 12
        for request in (*sent, *chats):
            _assert_whole(engine, request)
            assert request.num_preemptions == 0

    def test_one_person_more_than_the_spare_slots_waits_for_the_next_slot(
        self, model_dir: Path
    ) -> None:
        """Beyond the spare slots the queue decides: the person before research."""
        engine = _engine(model_dir)
        scheduler = engine.scheduler
        sent, keep_streams_busy = self._study(engine, replies=6)
        chats = [_chat("chat1", max_tokens=60), _chat("chat2", max_tokens=60)]
        engine.add(*chats)
        engine.step()
        assert len(scheduler.running) == _SLOTS
        third = _chat("chat3")
        engine.add(third)

        for _ in range(400):
            keep_streams_busy()
            output = engine.step()
            assert not output.preempted_req_ids
            assert len(scheduler.running) <= _SLOTS
            if "chat3" in output.num_scheduled_tokens:
                break
        # It got the slot of the first reply of the study that ended.
        assert [r.is_finished() for r in sent].count(True) >= 1
        assert not any(chat.is_finished() for chat in chats)

        # The study sends its next reply; with three people on four slots it waits.
        keep_streams_busy()
        displaced = sent[-1]
        output = engine.step()
        assert displaced.request_id not in output.num_scheduled_tokens
        assert displaced in list(scheduler.waiting)
        assert len(scheduler.running) == _SLOTS
        assert not output.preempted_req_ids
        engine.finish()
        for request in (*sent, *chats, third):
            _assert_whole(engine, request)
