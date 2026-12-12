# SPDX-License-Identifier: Apache-2.0

"""Isolate long sparse-attention prefills in the GLM precision configuration."""

from itertools import chain, takewhile

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, RequestQueue
from vllm.v1.request import Request

_MAX_BATCHED_TOKENS = 64
_MAX_ACTIVE_REQUESTS = 4


class ExclusiveLongPrefillAsyncScheduler(AsyncScheduler):
    """Round-robin isolated long prefill forwards, interleaved with native decode/short batches."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.horizon = getattr(self.vllm_config.model_config.hf_text_config, "index_topk", None)
        conf = self.scheduler_config
        if type(self.horizon) is not int or self.horizon <= 0:
            raise ValueError("Exclusive long prefill requires a model with positive index_topk.")
        if (
            not conf.enable_chunked_prefill
            or conf.policy != "fcfs"
            or conf.long_prefill_token_threshold
            or conf.long_prefill_token_threshold_adaptive
            or conf.max_num_batched_tokens != _MAX_BATCHED_TOKENS
            or self.max_num_scheduled_tokens != _MAX_BATCHED_TOKENS
            or self.max_num_active_reqs != _MAX_ACTIVE_REQUESTS
            or self.vllm_config.speculative_config
            or self.num_prefill_lookahead
            or self.need_mamba_block_aligned_split
            or self.lora_config
            or self.connector
            or self.ec_connector
            or self.cache_config.enable_prefix_caching
            or self.parallel_config.pipeline_parallel_size != 1
            or self.parallel_config.data_parallel_size != 1
        ):
            raise ValueError("Unsupported topology, cache, or scheduling configuration for exclusive long prefill.")
        self._last_long_turn: dict[Request, int] = {}
        self._last_exclusive_step: int | None = None
        self._owner: Request | None = None
        self._ordinary: set[Request] | None = None
        self._waiting_readiness: dict[Request, bool] = {}

    def _is_long_prefill(self, request: Request) -> bool:
        # Preemption resets the computed count and replays the prompt plus
        # existing output. After admission, upstream tracks the remaining
        # prefill chunks separately from ordinary one-token decodes.
        return (
            (request.num_computed_tokens == 0 or request.is_prefill_chunk)
            and request.num_tokens > self.horizon
            and not request.has_encoder_inputs
            and not request.use_structured_output
            and not request.resumable
            and request.pooling_params is None
        )

    def _waiting_candidates(self) -> list[Request]:
        free = max(0, self.max_num_active_reqs - len(self.running) - self.num_waiting_for_streaming_input)
        if not free or self.pause_state == PauseState.PAUSED_ALL:
            return []
        admissions = self.waiting if self.pause_state == PauseState.UNPAUSED else ()
        waiting = []
        for request in chain(self.kv_holding_waiting, admissions):
            # Native readiness may promote a grammar request or record its error.
            # Reuse the result in the native scan so those effects occur only once.
            ready = super()._handle_blocked_waiting_request(request)
            if request.num_stale_output_tokens and not request.drop_stale_output:
                ready = False
            self._waiting_readiness[request] = ready
            if not ready:
                continue
            waiting.append(request)
            if len(waiting) == free or self._is_long_prefill(request):
                break
        return waiting

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        if request in self._waiting_readiness:
            return self._waiting_readiness[request]
        return super()._handle_blocked_waiting_request(request)

    def _waiting_head_fits(self, request: Request) -> bool:
        """Check native KV admission before giving a waiter the entire step."""
        cache = self.kv_cache_manager
        if request.has_encoder_inputs or getattr(cache, "reclaim_blocks", None) is not None:
            # Only the native allocation path can plan encoder inputs or reclaim blocks.
            return True
        # Prefix caching and connectors are disabled. A resumed streaming
        # request can still hold blocks, which the coordinator accounts for.
        computed = request.num_computed_tokens
        end = min(request.num_tokens, self.max_model_len)
        if not self.scheduler_reserve_full_isl:
            end = min(end, computed + self.max_num_scheduled_tokens)
        needed = cache.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=end,
            new_computed_blocks=cache.empty_kv_cache_blocks.blocks,
            num_encoder_tokens=0,
            total_computed_tokens=computed,
            num_local_computed_tokens=computed,
            num_tokens_main_model=end,
            apply_admission_cap=self.scheduler_reserve_full_isl,
            prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
        )
        return needed + cache.watermark_blocks <= cache.block_pool.get_num_free_blocks()

    def _can_join_turn(self, request: Request) -> bool:
        if self._owner is not None:
            return request is self._owner
        return self._ordinary is None or request in self._ordinary

    def _next_waiting_queue(self, take_async_kv: bool) -> RequestQueue:
        queue = super()._next_waiting_queue(take_async_kv)
        if queue and (self._owner is not None or self._ordinary is not None):
            # Let upstream skip blocked heads. Stop at the first ready request
            # reserved for another turn, before KV lookup. A zero token grant
            # here would requeue the whole tail and count it as deferred.
            head = queue.peek_request()
            if self._waiting_readiness.get(head, True) and not self._can_join_turn(head):
                return FCFSRequestQueue()
        return queue

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        try:
            return self._schedule_exclusive(throttle_prefills)
        finally:
            self._waiting_readiness.clear()
            self._owner = None
            self._ordinary = None

    def _decode_finished(self, request: Request) -> bool:
        # A final async output can still occupy a slot while another request
        # needs prefill. Use the native limit check when it is available.
        if not request.num_output_placeholders:
            return False
        if hasattr(AsyncScheduler, "_needs_no_more_steps"):
            return self._needs_no_more_steps(request)
        # vLLM 0.34 keeps this condition inline in Scheduler.schedule().
        return request.num_computed_tokens + 2 - request.num_output_placeholders >= (
            request.num_prompt_tokens + request.max_tokens
        )

    def _prefills_deferred(self, throttle: bool) -> bool:
        # Follow upstream's cadence before reserving a turn. vLLM 0.34
        # applies the local interval here, newer engines pass it as throttle.
        hold = getattr(self, "prefill_hold", None)
        if hold is not None:
            return hold.hold
        interval = getattr(self, "local_prefill_interval", 1)
        if interval > 1 and self.num_executed_steps + 1 - self.last_prefill_step < interval:
            throttle = True
        return throttle and not self.prefill_capacity_bound

    def _schedule_exclusive(self, throttle_prefills: bool) -> SchedulerOutput:
        if self._prefills_deferred(throttle_prefills) and any(not r.is_prefill_chunk for r in self.running):
            return super().schedule(throttle_prefills=throttle_prefills)
        waiting = self._waiting_candidates()
        long_prefills = [r for r in self.running if self._is_long_prefill(r)]
        num_running_long = len(long_prefills)
        if waiting and self._is_long_prefill(waiting[0]):
            long_prefills.append(waiting[0])
        self._last_long_turn = {r: self._last_long_turn.get(r, self.current_step) for r in long_prefills}
        ordinary = [r for r in self.running if not self._is_long_prefill(r) and not self._decode_finished(r)]
        num_running_ordinary = len(ordinary)
        ordinary.extend(takewhile(lambda r: not self._is_long_prefill(r), waiting))
        # A new long can enter only at the first ready position. Leave queue
        # mutation and blocked-request skip/requeue ordering to the native scan.
        turn_order = self._last_long_turn.__getitem__
        owner = None
        # Throttled decode steps pay the decode turn, but a short prefill
        # still needs its next eligible turn, including a queued FCFS head.
        decode_due = self._last_exclusive_step == self.current_step and num_running_ordinary > 0
        short_due = self._last_exclusive_step is not None and (
            len(ordinary) > num_running_ordinary or any(r.is_prefill_chunk for r in ordinary)
        )
        if long_prefills and not (decode_due or short_due):
            owner = min(long_prefills, key=turn_order)
        if waiting and self.running:
            # Only probe if the selected turn would exclude every running
            # request. A rejected FCFS head must not force an idle forward.
            waiting_turn = owner is waiting[0] or (owner is None and not num_running_ordinary)
            if waiting_turn and not self._waiting_head_fits(waiting[0]):
                owner = min(long_prefills[:num_running_long], key=turn_order, default=None)
        self._owner = owner
        if owner is None and (long_prefills or len(ordinary) < len(self.running) + len(waiting)):
            self._ordinary = set(ordinary)
        try:
            out = super().schedule(throttle_prefills=throttle_prefills)
            if owner is not None:
                # Rotate even after an unsuccessful attempt, so one blocked allocation cannot monopolize turns.
                self._last_long_turn[owner] = self.current_step
                if set(out.num_scheduled_tokens) - {owner.request_id}:
                    raise RuntimeError("Unexpected co-scheduling during an isolated long prefill.")
            return out
        finally:
            self._last_exclusive_step = self.current_step if owner is not None else None

    def _reserve_prefill_lookahead(self, request: Request, computed: int, budget: int) -> int:
        budget = super()._reserve_prefill_lookahead(request, computed, budget)
        if not self._can_join_turn(request):
            return 0
        if self._owner is not None:
            return min(
                budget,
                self.max_num_scheduled_tokens - computed % self.max_num_scheduled_tokens,
                request.num_tokens - computed,
            )
        # Upstream may skip an unready waiter and reach a new one beyond our bounded FCFS lookahead.
        if self._is_long_prefill(request):
            return 0
        return budget
