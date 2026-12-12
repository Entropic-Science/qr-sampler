"""The YieldingScheduler driven through vLLM's own scheduler (no model, no GPU).

``test_vllm_scheduler.py`` checks the freeze on a fake scheduler; here the
real one is built from a config, as the engine builds it, and stepped by an
engine loop that issues steps and hands them back in order, several in
flight as with pipeline parallelism. What is asserted is what a frozen reply
must have in common with one vLLM preempts itself: it gives up its KV blocks
and its place among the prefills in flight, keeps every token sampled for it,
and comes back as a resumed request whose token list is whole.

Skipped where vLLM is not installed. On the engine's machine, run it in the
engine's environment from a scratch copy of the repository.
"""

from __future__ import annotations

import itertools
import json
from collections import defaultdict, deque
from typing import TYPE_CHECKING, Any

import pytest

pytest.importorskip("vllm.v1.core.sched.scheduler")

from qr_sampler.engines.vllm import scheduler as scheduler_module
from qr_sampler.engines.vllm.adapter import _freeze_enabled
from qr_sampler.engines.vllm.freeze import read_mark
from qr_sampler.engines.vllm.scheduler import (
    YieldingAsyncScheduler,
    YieldingScheduler,
    missing_internals,
)

if TYPE_CHECKING:
    from pathlib import Path

_FLAG = "qr_sampler.engines.vllm.scheduler.YieldingScheduler"
_BLOCK_SIZE = 16
_BATCHED_TOKENS = 512
#: Steps the box's engine has out at once: one per pipeline stage.
_PIPELINE = 4


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A model folder with a config and nothing else: enough for a scheduler."""
    folder = tmp_path_factory.mktemp("model")
    config = {
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "n_ctx": 2048,
        "n_embd": 8,
        "n_head": 1,
        "n_layer": 1,
        "n_positions": 2048,
        "vocab_size": 128,
        "bos_token_id": 0,
        "eos_token_id": 0,
    }
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return folder


@pytest.fixture(autouse=True)
def _freeze_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    registry = tmp_path / "freeze"
    monkeypatch.setenv("QR_FREEZE_DIR", str(registry))
    return registry


def _config(
    model_dir: Path,
    *,
    asynchronous: bool,
    policy: str = "fcfs",
    scheduler_cls: Any = _FLAG,
) -> Any:
    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig

    model_config = ModelConfig(model=str(model_dir), skip_tokenizer_init=True, seed=0)
    scheduler_config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=_BATCHED_TOKENS,
        max_model_len=model_config.max_model_len,
        is_encoder_decoder=False,
        enable_chunked_prefill=True,
        async_scheduling=asynchronous,
        policy=policy,
        scheduler_cls=scheduler_cls,
    )
    cache_config = CacheConfig(block_size=_BLOCK_SIZE, enable_prefix_caching=False)
    return VllmConfig(
        model_config=model_config, scheduler_config=scheduler_config, cache_config=cache_config
    )


def _build(config: Any, num_blocks: int = 512) -> Any:
    """Build the scheduler as ``EngineCore.__init__`` does."""
    import torch
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
    from vllm.v1.structured_output import StructuredOutputManager

    spec = FullAttentionSpec(
        block_size=_BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
    )
    config.cache_config.num_gpu_blocks = num_blocks
    scheduler_cls = config.scheduler_config.get_scheduler_cls()
    return scheduler_cls(
        vllm_config=config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(config),
        include_finished_set=False,
        log_stats=False,
        block_size=_BLOCK_SIZE,
        hash_block_size=_BLOCK_SIZE,
    )


_arrivals = itertools.count(1)


def _request(
    rid: str,
    *,
    research: bool,
    prompt_tokens: int = 20,
    max_tokens: int = 12,
    priority: int = 0,
) -> Any:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    extra = {"qr_request_class": "research", "qr_request_id": rid} if research else None
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True, extra_args=extra)
    return Request(
        request_id=rid,
        prompt_token_ids=[1 + (i % 100) for i in range(prompt_tokens)],
        sampling_params=params,
        pooling_params=None,
        arrival_time=float(next(_arrivals)),
        priority=priority,
    )


class _Engine:
    """vLLM's engine loop without a model: steps are issued, then handed back in order.

    A step samples one token for every request it finishes the known tokens
    of; the tokens are numbered as they are sampled, so a reply's tokens can
    be compared with what was sampled for it.
    """

    def __init__(self, scheduler: Any, depth: int = _PIPELINE) -> None:
        self.scheduler = scheduler
        self.depth = depth
        self.in_flight: deque[tuple[Any, dict[str, bool]]] = deque()
        self.sampled: dict[str, list[int]] = defaultdict(list)
        self.outputs: list[Any] = []
        self._tokens = itertools.count(1000)

    def add(self, *requests: Any) -> None:
        for request in requests:
            self.scheduler.add_request(request)

    def issue(self) -> Any:
        output = self.scheduler.schedule(False)
        samples = {
            rid: not self.scheduler.requests[rid].is_prefill_chunk
            for rid in output.num_scheduled_tokens
        }
        self.in_flight.append((output, samples))
        self.outputs.append(output)
        return output

    def hand_back(self) -> None:
        from vllm.v1.outputs import ModelRunnerOutput

        output, samples = self.in_flight.popleft()
        req_ids = list(output.num_scheduled_tokens)
        tokens: list[list[int]] = []
        for rid in req_ids:
            if samples[rid]:
                token = next(self._tokens)
                self.sampled[rid].append(token)
                tokens.append([token])
            else:
                tokens.append([])
        self.scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=req_ids,
                req_id_to_index={rid: index for index, rid in enumerate(req_ids)},
                sampled_token_ids=tokens,
            ),
        )

    def step(self) -> Any:
        """One turn of the engine: wait for the oldest step when all are out, then issue."""
        if len(self.in_flight) >= self.depth:
            self.hand_back()
        return self.issue()

    def run(self, steps: int) -> list[Any]:
        return [self.step() for _ in range(steps)]

    def drain(self) -> None:
        while self.in_flight:
            self.hand_back()

    def finish(self, max_steps: int = 400) -> None:
        for _ in range(max_steps):
            if not self.scheduler.has_unfinished_requests():
                break
            self.step()
        self.drain()
        assert not self.scheduler.has_unfinished_requests()


def _scheduled(output: Any) -> set[str]:
    return set(output.num_scheduled_tokens)


def _blocks(scheduler: Any, request: Any) -> int:
    return len(scheduler.kv_cache_manager.get_block_ids(request.request_id)[0])


def _assert_whole(engine: _Engine, request: Any) -> None:
    """The reply is the tokens sampled for it, in order, each once, to its limit.

    With several steps out, vLLM issues a step or two past a reply's last
    token and drops what they sample; so the reply is the head of the list.
    """
    reply = list(request.output_token_ids)
    assert len(reply) == request.max_tokens
    assert reply == engine.sampled[request.request_id][: len(reply)]


class TestBuilding:
    @pytest.mark.parametrize(
        ("asynchronous", "expected"),
        [(True, YieldingAsyncScheduler), (False, YieldingScheduler)],
    )
    def test_the_flag_builds_the_scheduler_vllm_would_have_used(
        self, model_dir: Path, asynchronous: bool, expected: type
    ) -> None:
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler

        config = _config(model_dir, asynchronous=asynchronous)
        assert config.scheduler_config.get_scheduler_cls() is YieldingScheduler
        scheduler = _build(config)
        assert type(scheduler) is expected
        assert isinstance(scheduler, AsyncScheduler) is asynchronous
        assert missing_internals(scheduler) == []
        # The logits processor honours the freezes of what was built.
        assert _freeze_enabled(config) is True

    def test_the_async_class_is_refused_on_a_synchronous_engine(self, model_dir: Path) -> None:
        config = _config(model_dir, asynchronous=False, scheduler_cls=YieldingAsyncScheduler)
        with pytest.raises(RuntimeError, match="does not match this engine"):
            _build(config)

    def test_a_vllm_without_an_internal_is_refused_at_start(
        self, model_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(scheduler_module, "WAITING_QUEUES", ("waiting", "queue_of_the_future"))
        with pytest.raises(RuntimeError, match="queue_of_the_future"):
            _build(_config(model_dir, asynchronous=True))


class TestWithoutInteractiveTraffic:
    @pytest.mark.parametrize("asynchronous", [True, False])
    def test_it_schedules_as_stock_vllm_does(self, model_dir: Path, asynchronous: bool) -> None:
        def trace(scheduler_cls: Any) -> list[Any]:
            engine = _Engine(
                _build(_config(model_dir, asynchronous=asynchronous, scheduler_cls=scheduler_cls))
            )
            engine.add(*(_request(f"r{n}", research=True) for n in range(6)))
            engine.finish()
            return [
                (dict(out.num_scheduled_tokens), sorted(out.preempted_req_ids or ()))
                for out in engine.outputs
            ]

        assert trace(_FLAG) == trace(None)


class TestFreeze:
    """Asynchronous scheduling with four steps out at once: the box's engine."""

    @staticmethod
    def _frozen(model_dir: Path, policy: str = "fcfs") -> tuple[_Engine, Any, Any, Any, Any]:
        engine = _Engine(_build(_config(model_dir, asynchronous=True, policy=policy)))
        first = _request("a", research=True, priority=1)
        second = _request("b", research=True, priority=1)
        engine.add(first, second)
        engine.run(7)
        interactive = _request("i", research=False, max_tokens=3)
        engine.add(interactive)
        freeze = engine.step()
        # Out now: three steps issued before the freeze, and the freezing one.
        assert len(engine.in_flight) == _PIPELINE
        return engine, first, second, interactive, freeze

    def test_running_research_gives_up_what_a_preempted_request_does(
        self, model_dir: Path, _freeze_registry: Path
    ) -> None:
        from vllm.v1.request import RequestStatus

        engine, first, second, interactive, freeze = self._frozen(model_dir)
        scheduler = engine.scheduler

        assert freeze.preempted_req_ids == {"a", "b"}
        # The interactive request is admitted in the step that freezes.
        assert _scheduled(freeze) == {"i"}
        assert scheduler.running == [interactive]
        for request in (first, second):
            assert request.status == RequestStatus.PREEMPTED
            assert request.num_computed_tokens == 0
            assert request.num_preemptions == 1
            assert _blocks(scheduler, request) == 0
            assert request not in scheduler._inflight_prefills
        assert list(scheduler.waiting) == [first, second]
        assert (scheduler.interactive_active, scheduler.research_frozen) == (True, 2)

    def test_tokens_of_steps_in_flight_are_kept_and_counted(
        self, model_dir: Path, _freeze_registry: Path
    ) -> None:
        from vllm.v1.request import RequestStatus

        engine, first, _, _, _ = self._frozen(model_dir)
        returned, in_flight = first.num_output_tokens, first.num_output_placeholders
        assert in_flight == _PIPELINE - 1
        mark = read_mark("a", _freeze_registry)
        assert mark is not None and mark.token_index == returned + in_flight

        engine.drain()

        assert first.num_output_tokens == returned + in_flight
        assert first.num_output_placeholders == 0
        assert list(first.output_token_ids) == engine.sampled["a"]
        assert first.status == RequestStatus.PREEMPTED

    def test_the_reply_comes_back_whole(self, model_dir: Path, _freeze_registry: Path) -> None:
        """Resumed as after a preemption, and every sampled token is in it once."""
        from vllm.v1.request import RequestStatus

        engine, first, second, interactive, _ = self._frozen(model_dir)
        scheduler = engine.scheduler
        resumed_at: dict[str, Any] = {}
        for _ in range(60):
            output = engine.step()
            cached = output.scheduled_cached_reqs
            for index, rid in enumerate(cached.req_ids):
                if rid in cached.resumed_req_ids and rid not in resumed_at:
                    resumed_at[rid] = (
                        cached.num_output_tokens[index],
                        list(cached.all_token_ids[rid]),
                    )
            if len(resumed_at) == 2:
                break
        assert interactive.status == RequestStatus.FINISHED_LENGTH_CAPPED
        assert set(resumed_at) == {"a", "b"}
        for request in (first, second):
            num_output_tokens, all_token_ids = resumed_at[request.request_id]
            # What the worker rebuilds the reply from: prompt, then every
            # token sampled before the freeze, none of them still on its way.
            assert all_token_ids[: request.num_prompt_tokens] == request.prompt_token_ids
            output_tokens = all_token_ids[request.num_prompt_tokens :]
            assert num_output_tokens == len(output_tokens) > 0
            assert output_tokens == engine.sampled[request.request_id][:num_output_tokens]
            mark = read_mark(request.request_id, _freeze_registry)
            assert mark is not None and mark.thawed_at is not None
            assert mark.token_index == num_output_tokens

        engine.finish()

        for request in (first, second):
            assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
            _assert_whole(engine, request)
            assert request.num_preemptions == 1
            assert read_mark(request.request_id, _freeze_registry) is None
        assert scheduler._frozen == {}

    def test_an_aborted_interactive_request_does_not_bring_it_back_early(
        self, model_dir: Path
    ) -> None:
        from vllm.v1.request import RequestStatus

        engine, first, second, _, _ = self._frozen(model_dir)
        scheduler = engine.scheduler
        scheduler.finish_requests("i", RequestStatus.FINISHED_ABORTED)

        # Each turn hands back one of the three steps issued before the freeze.
        for still_out in (2, 1):
            output = engine.step()
            assert first.num_output_placeholders == still_out
            assert _scheduled(output) == set()
            assert (scheduler.interactive_active, scheduler.research_frozen) == (False, 2)

        # The third is back: nothing of the replies is on its way any more.
        output = engine.step()
        assert _scheduled(output) == {"a", "b"}
        cached = output.scheduled_cached_reqs
        assert cached.resumed_req_ids == {"a", "b"}
        for index, rid in enumerate(cached.req_ids):
            held = len(cached.all_token_ids[rid]) - scheduler.requests[rid].num_prompt_tokens
            assert cached.num_output_tokens[index] == held
        assert scheduler.research_frozen == 0
        engine.finish()
        for request in (first, second):
            _assert_whole(engine, request)

    def test_vllm_alone_would_bring_it_back_with_tokens_in_flight(
        self, model_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Why the scheduler waits. Without the wait, vLLM tells the worker that
        the resumed reply has more output tokens than its token list holds: the
        worker would take prompt tokens for output. If this test fails, vLLM
        has closed the gap and the wait may no longer be needed."""
        from vllm.v1.request import RequestStatus

        monkeypatch.setattr(YieldingScheduler, "_awaits_return", lambda self, request: False)
        engine, first, _, _, _ = self._frozen(model_dir)
        engine.scheduler.finish_requests("i", RequestStatus.FINISHED_ABORTED)

        cached = engine.step().scheduled_cached_reqs

        assert "a" in cached.resumed_req_ids
        index = cached.req_ids.index("a")
        held = len(cached.all_token_ids["a"]) - first.num_prompt_tokens
        assert cached.num_output_tokens[index] > held

    def test_a_reply_that_ends_in_a_step_in_flight_is_forgotten(
        self, model_dir: Path, _freeze_registry: Path
    ) -> None:
        from vllm.v1.request import RequestStatus

        engine = _Engine(_build(_config(model_dir, asynchronous=True)))
        research = _request("a", research=True, max_tokens=2)
        engine.add(research)
        engine.issue()
        engine.issue()
        assert research.num_output_placeholders == 2
        interactive = _request("i", research=False, max_tokens=2)
        engine.add(interactive)
        freeze = engine.issue()
        assert freeze.preempted_req_ids == {"a"}
        assert read_mark("a", _freeze_registry) is not None

        engine.finish()

        assert research.status == RequestStatus.FINISHED_LENGTH_CAPPED
        _assert_whole(engine, research)
        assert read_mark("a", _freeze_registry) is None
        assert engine.scheduler._frozen == {}

    def test_priority_policy(self, model_dir: Path) -> None:
        """The box's policy: the queues order by priority, then arrival."""
        engine, first, second, interactive, freeze = self._frozen(model_dir, policy="priority")
        assert freeze.preempted_req_ids == {"a", "b"}
        assert _scheduled(freeze) == {"i"}
        assert list(engine.scheduler.waiting) == [first, second]
        engine.finish()
        for request in (first, second, interactive):
            _assert_whole(engine, request)


class TestSecondWaitingQueue:
    def test_research_passed_over_in_an_earlier_step_is_withheld_there(
        self, model_dir: Path
    ) -> None:
        """vLLM admits from ``skipped_waiting`` before ``waiting``."""
        engine = _Engine(_build(_config(model_dir, asynchronous=True)))
        scheduler = engine.scheduler
        passed_over = _request("g", research=True)
        # Where vLLM leaves a request it could not admit in a step.
        scheduler.skipped_waiting.add_request(passed_over)
        scheduler.requests["g"] = passed_over
        interactive = _request("i", research=False, max_tokens=2)
        engine.add(interactive)

        output = engine.step()

        assert _scheduled(output) == {"i"}
        assert list(scheduler.skipped_waiting) == [passed_over]
        assert list(scheduler.waiting) == []
        assert (scheduler.interactive_active, scheduler.research_frozen) == (True, 1)

        engine.finish()
        _assert_whole(engine, passed_over)
        _assert_whole(engine, interactive)


class TestPrefillInFlight:
    def test_a_reply_frozen_between_two_chunks_of_its_prompt(self, model_dir: Path) -> None:
        """Its place among the prefills in flight is given up and taken again."""
        from vllm.v1.request import RequestStatus

        engine = _Engine(_build(_config(model_dir, asynchronous=True)))
        scheduler = engine.scheduler
        research = _request("a", research=True, prompt_tokens=_BATCHED_TOKENS + 200, max_tokens=4)
        engine.add(research)
        first_chunk = engine.issue()
        assert first_chunk.num_scheduled_tokens == {"a": _BATCHED_TOKENS}
        assert research in scheduler._inflight_prefills
        assert _blocks(scheduler, research) > 0

        interactive = _request("i", research=False, max_tokens=2)
        engine.add(interactive)
        freeze = engine.issue()

        assert freeze.preempted_req_ids == {"a"}
        assert research.status == RequestStatus.PREEMPTED
        assert research not in scheduler._inflight_prefills
        assert _blocks(scheduler, research) == 0
        assert research.num_computed_tokens == 0

        again: Any = None
        for _ in range(40):
            output = engine.step()
            if "a" in output.num_scheduled_tokens:
                again = output
                break
        assert again is not None and interactive.is_finished()
        # From the first token of the prompt, as after a preemption.
        assert again.num_scheduled_tokens["a"] == _BATCHED_TOKENS
        assert "a" in again.scheduled_cached_reqs.resumed_req_ids
        assert research in scheduler._inflight_prefills

        engine.finish()
        assert research.status == RequestStatus.FINISHED_LENGTH_CAPPED
        _assert_whole(engine, research)
        assert scheduler._inflight_prefills == set()


class TestSynchronousScheduling:
    """``--async-scheduling false`` with pipeline parallelism: one step out per reply."""

    def test_freeze_and_return(self, model_dir: Path) -> None:
        from vllm.v1.request import RequestStatus

        engine = _Engine(_build(_config(model_dir, asynchronous=False)))
        research = _request("a", research=True)
        engine.add(research)
        engine.run(6)
        interactive = _request("i", research=False, max_tokens=2)
        engine.add(interactive)
        freeze = engine.step()
        assert freeze.preempted_req_ids == {"a"}
        engine.scheduler.finish_requests("i", RequestStatus.FINISHED_ABORTED)

        engine.finish()

        assert research.status == RequestStatus.FINISHED_LENGTH_CAPPED
        _assert_whole(engine, research)
