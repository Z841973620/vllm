# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bridge one scheduled DFlash2 decode and a batch of verification paths."""

import time
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.sampler import Sampler

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import BatchReqState
    from vllm.v1.worker.gpu.spec_decode.dflash2.tree_cache import TreeCache

logger = init_logger(__name__)


class DFlash2Tree:
    """Only the target forward sees the extra rows.

    The scheduler, recurrent state maintenance, target sampling history and
    the next drafter step continue to see a single logical request.
    """

    def __init__(
        self,
        proposals: torch.Tensor,
        cache: "TreeCache",
        widths: torch.Tensor | None = None,
    ):
        _, self.width, self.depth = proposals.shape
        self.cache = cache
        self.proposals = proposals
        self.paths = torch.empty_like(proposals)
        self.last_requests: dict[str, int] = {}
        self.widths = widths
        self.width_counts = [0] * self.width
        self.width_ready = None
        self.width_staged = 0
        self.width_waits = 0
        self.width_wait_ns = 0
        if widths is not None:
            # The graph returns the budget in proposal order. Copy just that
            # vector, not logits or tokens, before the next CPU graph dispatch.
            self.host_widths = torch.empty_like(
                widths, device="cpu", pin_memory=widths.is_cuda
            )
            # Most rounds run ahead of the GPU. Sleep until the small event
            # completes instead of spinning for the entire preceding forward.
            if widths.is_cuda:
                self.width_ready = torch.cuda.Event(blocking=True)
            self.width_rows: dict[str, int] = {}

    def record(self, batch: InputBatch, num_spec_tokens: int) -> None:
        # The next decode need not have the same batch order, or even the
        # same batch size. Never use an old path after a slot is recycled.
        if num_spec_tokens != self.depth:
            self.last_requests.clear()
            return
        self.last_requests = dict(zip(batch.req_ids, batch.idx_mapping_np.tolist()))
        if self.widths is not None:
            self.width_rows = {rid: i for i, rid in enumerate(batch.req_ids)}
            self.host_widths[: batch.num_reqs].copy_(
                self.widths[: batch.num_reqs], non_blocking=True
            )
            if self.width_ready is not None:
                self.width_ready.record()
        self.paths.index_copy_(0, batch.idx_mapping, self.proposals[: batch.num_reqs])

    def width_pending(self) -> bool:
        """Fixed widths and already completed transfers never need staging."""
        return self.width_ready is not None and not self.width_ready.query()

    def choose_width(self, req_id: str, *, staged: bool = False) -> int:
        """Called only for an eligible request with a matching proposal."""
        if self.widths is None:
            return self.width
        if self.width_pending():
            # Only wait for the proposal, never the entire device. Using a
            # previous round's score could expand a different request's paths.
            assert self.width_ready is not None
            start = time.perf_counter_ns()
            with gpu_sync_allowed():
                self.width_ready.synchronize()
            self.width_wait_ns += time.perf_counter_ns() - start
            self.width_waits += 1
        width = int(self.host_widths[self.width_rows[req_id]])
        if not 1 <= width <= self.width:
            raise RuntimeError(f"Invalid DFlash2 path budget: {width}")
        self.width_counts[width - 1] += 1
        self.width_staged += int(staged and width == 1)
        steps = sum(self.width_counts)
        if steps % 512 == 0:
            logger.info(
                "DFlash2 steps by path count (1..%d): %s, reused staging=%d, "
                "width waits=%d, CPU wait=%.3f ms/step",
                self.width,
                self.width_counts,
                self.width_staged,
                self.width_waits,
                self.width_wait_ns / (steps * 1e6),
            )
        return width

    def eligible(
        self, state: "BatchReqState", sampler: Sampler, structured: bool
    ) -> bool:
        # No prefill tails (including placeholder drafts), trimmed budgets,
        # grammar masks or outputs that require path-specific logprobs.
        return (
            len(state.req_ids) == 1
            and not state.has_prefill
            and not structured
            and state.num_tokens == self.depth + 1
            and state.num_draft_tokens_np is not None
            and int(state.num_draft_tokens_np[0]) == self.depth
            and self.last_requests.get(state.req_ids[0]) == int(state.idx_mapping_np[0])
            and type(sampler) is Sampler
            and not sampler.return_sampling_mask
            and sampler.trace_replay_state is None
            and sampler.get_logprobs_dims(state.idx_mapping_np) is None
        )

    def expand(
        self, state: "BatchReqState", width: int | None = None
    ) -> "BatchReqState":
        assert state.num_draft_tokens_np is not None
        assert not state.has_prefill and state.max_seq_len_np is None
        w = self.width if width is None else width
        assert 2 <= w <= self.width
        return state._replace(
            req_ids=state.req_ids * w,
            num_tokens=state.num_tokens * w,
            num_scheduled_tokens=np.repeat(state.num_scheduled_tokens, w),
            num_draft_tokens_np=np.repeat(state.num_draft_tokens_np, w),
            idx_mapping_np=np.repeat(state.idx_mapping_np, w),
            prefill_len_np=np.repeat(state.prefill_len_np, w),
            num_computed_prefill_tokens_np=np.repeat(
                state.num_computed_prefill_tokens_np, w
            ),
            is_prefilling_np=np.repeat(state.is_prefilling_np, w),
        )

    def prepare_paths(self, batch: InputBatch) -> InputBatch:
        """Install siblings in the forward buffers and retain a logical view."""
        length = self.depth + 1
        assert batch.num_tokens == batch.num_reqs * length
        assert batch.num_draft_tokens_per_req is not None
        assert batch.fast_prefill is None and batch.dcp_local_seq_lens is None
        inputs = batch.input_ids[: batch.num_tokens].view(batch.num_reqs, length)
        # prepare_inputs has already set each anchor and the primary path.
        inputs[1:, 1:].copy_(
            self.paths[int(batch.idx_mapping_np[0]), 1 : batch.num_reqs]
        )
        return replace(
            batch,
            req_ids=batch.req_ids[:1],
            num_reqs=1,
            num_reqs_after_padding=1,
            idx_mapping=batch.idx_mapping[:1],
            idx_mapping_np=batch.idx_mapping_np[:1],
            expanded_idx_mapping=batch.expanded_idx_mapping[:length],
            expanded_local_pos=batch.expanded_local_pos[:length],
            num_scheduled_tokens=batch.num_scheduled_tokens[:1],
            num_tokens=length,
            num_tokens_after_padding=length,
            num_draft_tokens=self.depth,
            num_draft_tokens_per_req=batch.num_draft_tokens_per_req[:1],
            query_start_loc=batch.query_start_loc[:2],
            query_start_loc_np=batch.query_start_loc_np[:2],
            seq_lens=batch.seq_lens[:1],
            seq_lens_cpu_upper_bound=batch.seq_lens_cpu_upper_bound[:1],
            num_computed_tokens_np=batch.num_computed_tokens_np[:1],
            prefill_len_np=batch.prefill_len_np[:1],
            num_computed_prefill_tokens_np=batch.num_computed_prefill_tokens_np[:1],
            is_prefilling_np=batch.is_prefilling_np[:1],
            input_ids=batch.input_ids[:length],
            positions=batch.positions[:length],
            is_padding=batch.is_padding[:length],
            logits_indices=batch.logits_indices[:length],
            cu_num_logits=batch.cu_num_logits[:2],
            cu_num_logits_np=batch.cu_num_logits_np[:2],
            prompt_lens=batch.prompt_lens[:1]
            if batch.prompt_lens is not None
            else None,
        )

    def commit(
        self,
        batch: InputBatch,
        logical: InputBatch,
        winner: torch.Tensor,
        num_sampled: torch.Tensor,
    ) -> torch.Tensor:
        self.cache.commit(winner, num_sampled)
        # No scalar D2H. Logical positions and logits indices are identical
        # on all paths, but the token IDs and hidden states are path-specific.
        rows = winner * logical.num_tokens + logical.logits_indices
        logical.input_ids = batch.input_ids.index_select(0, rows)
        return rows
