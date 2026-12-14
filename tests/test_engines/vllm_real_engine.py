"""vLLM's real scheduler built from a config and stepped without a model or GPU.

Shared by the tests that drive the engine's own scheduler
(``test_vllm_slot_rule.py``). Import it only after
``pytest.importorskip("vllm.v1.core.sched.scheduler")``.
"""

from __future__ import annotations

import itertools
from collections import defaultdict, deque
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

_BLOCK_SIZE = 16
_BATCHED_TOKENS = 512
#: Steps the box's engine has out at once: one per pipeline stage.
_PIPELINE = 4


def _config(
    model_dir: Path,
    *,
    asynchronous: bool,
    policy: str = "fcfs",
    scheduler_cls: Any = None,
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


def _assert_whole(engine: _Engine, request: Any) -> None:
    """The reply is the tokens sampled for it, in order, each once, to its limit.

    With several steps out, vLLM issues a step or two past a reply's last
    token and drops what they sample; so the reply is the head of the list.
    """
    reply = list(request.output_token_ids)
    assert len(reply) == request.max_tokens
    assert reply == engine.sampled[request.request_id][: len(reply)]
