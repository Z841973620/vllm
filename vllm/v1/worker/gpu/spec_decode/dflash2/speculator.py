# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dflash2.cost_tree import build_cost_tree

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.dflash2.draft_head import DraftHead


@triton.jit
def _selector_walk_kernel(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
    DRAFT_TEMPERATURE_SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    previous = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(
            scores_ptr + score_base + offsets,
            mask=mask & valid,
            other=float("-inf"),
        ).to(tl.float64 if USE_FP64 else tl.float32)
        if SAMPLE_PROBABILISTIC and DRAFT_TEMPERATURE_SCALE != 1.0:
            # Store the same proposal logits the walk samples. Verification
            # applies the request temperature to these cached logits.
            scores = tl.where(
                temperature > 0, scores / DRAFT_TEMPERATURE_SCALE, scores
            ).to(tl.float32)
        candidate_base = flat * top_k
        candidates = tl.load(
            candidate_ptr + candidate_base + offsets,
            mask=mask & valid,
            other=0,
        )

        # sample_pos is the predicted token's position P. Sampling keys a draw
        # by the position before the sampled token, P-1.
        sample_pos = tl.load(sample_pos_ptr + flat) - 1
        _, index = gumbel_noised_argmax(
            scores,
            candidates,
            mask & valid,
            seed,
            sample_pos,
            temperature if SAMPLE_PROBABILISTIC else 0.0,
            IS_DRAFTING=True,
            USE_FP64=USE_FP64,
        )

        tl.store(
            realized_scores_ptr + candidate_base + offsets,
            scores,
            mask=mask & valid,
        )
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(tokens_ptr + flat, token, mask=valid)
        previous = index


@triton.jit
def _cache_draft_logits_kernel(
    draft_logits_ptr,
    cached_candidate_ptr,
    candidate_ptr,
    scores_ptr,
    req_state_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    flat = tl.program_id(0)
    req_state = tl.load(req_state_ptr + flat)
    step = flat % num_steps
    offsets = tl.arange(0, BLOCK_K)
    mask = (req_state >= 0) & (offsets < top_k)
    candidate_base = flat * top_k
    cache_base = (req_state * num_steps + step) * top_k
    old_token_ids = tl.load(cached_candidate_ptr + cache_base + offsets, mask=mask)
    logits_base = (
        draft_logits_ptr
        + req_state * draft_logits_stride_0
        + step * draft_logits_stride_1
    )
    tl.store(logits_base + old_token_ids, -float("inf"), mask=mask)
    token_ids = tl.load(candidate_ptr + candidate_base + offsets, mask=mask)
    scores = tl.load(scores_ptr + candidate_base + offsets, mask=mask)
    tl.store(logits_base + token_ids, scores, mask=mask)
    tl.store(cached_candidate_ptr + cache_base + offsets, token_ids, mask=mask)


class CandidateSampler:
    """The shared DFlash2/LiLiCorr candidate walk and realized proposal cache."""

    def __init__(
        self,
        max_num_reqs: int,
        num_steps: int,
        top_k: int,
        device: torch.device,
        *,
        draft_temperature_scale: float = 1.0,
    ):
        self.num_steps = num_steps
        self.draft_temperature_scale = draft_temperature_scale
        self.top_k = top_k
        self.scores = torch.empty(
            max_num_reqs, num_steps, top_k, dtype=torch.float32, device=device
        )
        self.cached_candidate_ids = torch.zeros(
            self.scores.shape, dtype=torch.int64, device=device
        )

    def sample(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        num_reqs: int,
        sample_pos: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_tokens: torch.Tensor,
        draft_logits: torch.Tensor | None,
        use_fp64: bool,
    ) -> None:
        candidate_ids = candidate_ids.contiguous()
        sample_pos = sample_pos.contiguous()
        idx_mapping = idx_mapping.contiguous()
        block_k = triton.next_power_of_2(self.top_k)
        _selector_walk_kernel[(num_reqs,)](
            scores.contiguous(),
            candidate_ids.contiguous(),
            sample_pos,
            idx_mapping,
            temperature,
            seeds,
            draft_tokens,
            self.scores,
            num_steps=self.num_steps,
            top_k=self.top_k,
            BLOCK_K=block_k,
            SAMPLE_PROBABILISTIC=draft_logits is not None,
            USE_FP64=use_fp64,
            DRAFT_TEMPERATURE_SCALE=self.draft_temperature_scale,
            num_warps=1,
        )

        if draft_logits is not None:
            self._cache_draft_logits(
                candidate_ids, num_reqs * self.num_steps, idx_mapping, draft_logits
            )

    def _cache_draft_logits(
        self,
        candidate_ids: torch.Tensor,
        num_sample: int,
        idx_mapping: torch.Tensor,
        draft_logits: torch.Tensor,
    ) -> None:
        block_k = triton.next_power_of_2(self.top_k)
        _cache_draft_logits_kernel[(num_sample,)](
            draft_logits,
            self.cached_candidate_ids,
            candidate_ids,
            self.scores,
            idx_mapping,
            draft_logits.stride(0),
            draft_logits.stride(1),
            num_steps=self.num_steps,
            top_k=self.top_k,
            BLOCK_K=block_k,
            num_warps=1,
        )


def _build_draft_tree(
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    walked_scores: torch.Tensor,
    greedy_tokens: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Rank first divergences by how many additional prefixes they cover.

    Path zero is the selector's original greedy walk. Each other path takes
    one sibling at any depth and follows its own greedy successors. Distinct
    first divergences never overlap outside the trunk, so their expected
    additional accepted lengths are additive under the selector distribution.
    """
    _, width, steps = out.shape
    top_k = candidate_ids.shape[-1]
    out[:, 0].copy_(greedy_tokens)
    # Use the walk's actual choice even for tied logits.
    chosen = (
        (candidate_ids == greedy_tokens.unsqueeze(-1))
        .int()
        .argmax(dim=-1, keepdim=True)
    )
    gain = walked_scores.softmax(dim=-1, dtype=torch.float32)
    prefix = gain.gather(-1, chosen).cumprod(dim=1)
    gain[:, 1:].mul_(prefix[:, :-1])

    # Gain at a fork = P(prefix, sibling) * (1 + expected suffix length).
    # The selector is first order: each candidate indexes its own row of
    # next-step scores, not the row visited by the original walk.
    next_prob, successor = scores[:, 1:].softmax(-1, dtype=torch.float32).max(-1)
    length = torch.ones_like(gain[:, -1])
    for step in range(steps - 2, -1, -1):
        length = 1 + next_prob[:, step] * length.gather(1, successor[:, step])
        gain[:, step].mul_(length)

    gain.scatter_(-1, chosen, -1.0)
    forks = gain.flatten(1).topk(width - 1).indices
    depths = forks // top_k
    indices = forks % top_k
    for step in range(steps):
        if step:
            indices = torch.where(
                depths < step, successor[:, step - 1].gather(1, indices), indices
            )
        out[:, 1:, step].copy_(
            torch.where(
                depths > step,
                greedy_tokens[:, step, None],
                candidate_ids[:, step].gather(1, indices),
            )
        )


class DFlash2Speculator(DFlashSpeculator):
    _speculator_name = "DFlash2"
    _candidate_top_k_key = "selector_top_k"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        draft_config = self.draft_model_config.hf_config.dflash_config
        self.top_k = int(draft_config[self._candidate_top_k_key])
        config = getattr(vllm_config, "speculative_config", None)
        self.candidate_sampler = CandidateSampler(
            self.max_num_reqs,
            self.num_speculative_steps,
            self.top_k,
            device,
            draft_temperature_scale=getattr(config, "draft_temperature_scale", None)
            or 1.0,
        )
        self.tree_draft_tokens: torch.Tensor | None = None
        self.tree_widths: torch.Tensor | None = None
        self.tree_step_ms: torch.Tensor | None = None
        self.draft_head: DraftHead | None = None
        width = getattr(config, "dflash2_tree_width", 1)
        costs = getattr(config, "dflash2_tree_step_ms", None)
        if width > 1 or costs is not None:
            if type(self) is not DFlash2Speculator:
                raise ValueError("dflash2_tree_width requires a DFlash2 draft model.")
            if width > self.top_k:
                raise ValueError(
                    f"dflash2_tree_width={width} exceeds selector_top_k={self.top_k}."
                )
            self.tree_draft_tokens = self.draft_tokens.new_empty(
                self.max_num_reqs, width, self.num_speculative_steps
            )
            if costs is not None:
                self.tree_step_ms = torch.tensor(
                    costs, dtype=torch.float32, device=device
                )
                self.tree_widths = torch.empty(
                    self.max_num_reqs, dtype=torch.int32, device=device
                )

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        model = super().load_draft_model(target_model, target_attn_layer_names)
        config = getattr(self.vllm_config, "speculative_config", None)
        head_format = getattr(config, "dflash2_draft_head", None)
        if head_format is not None:
            from vllm.v1.worker.gpu.spec_decode.dflash2.draft_head import DraftHead

            self.draft_head = DraftHead(
                model.lm_head,
                model.candidate_logits_processor,
                self.top_k,
                shortlist=max(256 if head_format == "nvfp4" else 64, self.top_k),
                head_format=head_format,
            )
        return model

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # fp32 so the walk and the rejection that checks it read the same
        # distribution; -inf because the cache kernel writes only the K
        # candidates.
        return torch.float32, -float("inf")

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        last_hidden_states = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        num_sample = num_reqs * self.num_speculative_steps
        hidden_states = last_hidden_states[self.sample_indices[:num_sample]].view(
            num_reqs, self.num_speculative_steps, -1
        )
        flat_hidden = hidden_states.flatten(0, 1)
        if self.draft_head is None:
            candidate_ids, unary_logits = self.model.compute_candidates(flat_hidden)
        else:
            candidate_ids, unary_logits = self.draft_head(flat_hidden)
        candidate_ids = candidate_ids.view(
            num_reqs, self.num_speculative_steps, self.top_k
        )
        unary_logits = unary_logits.view_as(candidate_ids)
        scores = self._score_candidates(candidate_ids, unary_logits, hidden_states)
        if self.tree_step_ms is not None:
            assert self.tree_draft_tokens is not None and self.tree_widths is not None
            assert self.draft_logits is None and not self.enable_adaptive_verification
            paths = self.tree_draft_tokens[:num_reqs]
            build_cost_tree(
                candidate_ids,
                scores,
                self.tree_step_ms,
                paths,
                self.tree_widths[:num_reqs],
            )
            states = self.sample_idx_mapping[: num_sample : self.num_speculative_steps]
            paths.masked_fill_(states[:, None, None] < 0, -1)
            # The best full path is also a deterministic proposal for the
            # ordinary rejection sampler whenever only one path is admitted.
            self.draft_tokens[:num_reqs].copy_(paths[:, 0])
            return
        self.candidate_sampler.sample(
            candidate_ids,
            scores,
            num_reqs,
            self.sample_pos,
            self.sample_idx_mapping,
            self.temperature,
            self.seeds,
            self.draft_tokens,
            self.draft_logits,
            self.use_fp64_gumbel,
        )
        if self.tree_draft_tokens is not None:
            paths = self.tree_draft_tokens[:num_reqs]
            _build_draft_tree(
                candidate_ids,
                scores,
                self.candidate_sampler.scores[:num_reqs],
                self.draft_tokens[:num_reqs],
                paths,
            )
            # Graph padding is not a request. Keep the proposal in batch
            # order and let the runner scatter only the live rows.
            states = self.sample_idx_mapping[: num_sample : self.num_speculative_steps]
            paths.masked_fill_(states[:, None, None] < 0, -1)
        if self.enable_adaptive_verification:
            self._maybe_predict_acceptance(
                self.candidate_sampler.scores[:num_reqs].flatten(0, 1),
                self.sample_idx_mapping[:num_sample],
                self.sample_col[:num_sample],
            )

    def _score_candidates(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        num_reqs = candidate_ids.shape[0]
        anchor_token_ids = self.input_buffers.input_ids[
            : num_reqs * self.num_query_per_req : self.num_query_per_req
        ]
        return self.model.model.candidate_selector(
            candidate_ids, unary_logits, hidden_states, anchor_token_ids
        )
