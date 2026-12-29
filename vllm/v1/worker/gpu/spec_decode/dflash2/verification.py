# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Target sampling for a DFlash2 tree represented by full root-to-leaf paths."""

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.metrics.logits import get_num_nans
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler


def _walk_tree_reference(
    paths: torch.Tensor, draws: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Follow one target draw per visited prefix, including the bonus token.

    Each path starts with the same anchor. The first surviving row represents
    the current node, even if numerical noise makes other copies disagree.
    Never choose a row by how many of its *own* draws it could have accepted.
    """
    width, length = paths.shape
    live = paths.new_ones(width, dtype=torch.bool)
    winner = draws.new_zeros(1)
    num_sampled = paths.new_ones(1, dtype=torch.int32)
    tokens = []
    for step in range(length - 1):
        token = draws[:, step].gather(0, winner)
        tokens.append(token)
        live &= paths[:, step + 1] == token
        # max breaks ties at the first matching path. An empty frontier
        # stays empty, retaining the last valid row for the state commit.
        hit, child = live.to(torch.int32).max(dim=0, keepdim=True)
        winner = torch.where(hit.bool(), child, winner)
        num_sampled += hit
    tokens.append(draws[:, -1].gather(0, winner))
    sampled = torch.stack(tokens, dim=1)
    sampled.masked_fill_(torch.arange(length, device=draws.device) >= num_sampled, -1)
    return sampled, num_sampled, winner.squeeze(0)


@triton.jit
def _walk_tree_kernel(
    paths,
    draws,
    sampled,
    num_sampled,
    num_rejected,
    selected,
    WIDTH: tl.constexpr,
    LENGTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One lane per path. Always draw from the first surviving row, including
    # when branches sharing a prefix have numerically different target logits.
    row = tl.arange(0, BLOCK)
    live = row < WIDTH
    winner = tl.full((), 0, tl.int32)
    count = tl.full((), 1, tl.int32)
    for step in tl.static_range(LENGTH):
        token = tl.load(draws + winner * LENGTH + step)
        tl.store(sampled + step, tl.where(count > step, token, -1))
        if step + 1 < LENGTH:
            child = tl.load(paths + row * LENGTH + step + 1, mask=live, other=0)
            live = live & (child == token)
            first = tl.min(tl.where(live, row, WIDTH), axis=0)
            # A miss ends the accepted prefix. Keep its last valid cache row.
            winner = tl.where(first < WIDTH, first, winner)
            count += (first < WIDTH).to(tl.int32)
    tl.store(num_sampled, count)
    if num_rejected is not None:
        tl.store(num_rejected, LENGTH - count)
    tl.store(selected, winner)


def _walk_tree(
    paths: torch.Tensor,
    draws: torch.Tensor,
    num_rejected: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Walk small CUDA trees in one warp, including bonus and suffix masking."""
    width, length = paths.shape
    if (
        HAS_TRITON
        and paths.is_cuda
        and paths.device == draws.device
        and draws.shape == paths.shape
        and paths.is_contiguous()
        and draws.is_contiguous()
        and paths.dtype in (torch.int32, torch.int64)
        and draws.dtype == torch.int64
        and 2 <= width <= 32
        and 2 <= length <= 16
    ):
        sampled = draws.new_empty((1, length))
        num_sampled = paths.new_empty(1, dtype=torch.int32)
        winner = draws.new_empty(())
        _walk_tree_kernel[(1,)](
            paths,
            draws,
            sampled,
            num_sampled,
            num_rejected,
            winner,
            WIDTH=width,
            LENGTH=length,
            BLOCK=triton.next_power_of_2(width),
            num_warps=1,
        )
    else:
        sampled, num_sampled, winner = _walk_tree_reference(paths, draws)
        if num_rejected is not None:
            num_rejected.copy_(length - num_sampled)
    return sampled, num_sampled, winner


def verify_tree(
    sampler: Sampler, logits: torch.Tensor, batch: InputBatch
) -> tuple[SamplerOutput, torch.Tensor]:
    """Verify a single decode request expanded to W paths of K+1 tokens.

    The caller supplies dense path-major logits, unpadded request mappings
    and identical absolute positions across paths. All decisions stay on
    device. The returned row selects the path whose cache and hidden states
    must be committed, up to the accepted prefix only.
    """
    width = batch.num_reqs
    rows = logits.shape[0]
    assert rows == batch.num_tokens and rows % width == 0
    length = rows // width
    input_ids = batch.input_ids[:rows]
    positions = batch.positions[:rows]
    num_nans = get_num_nans(logits) if sampler.compute_nans else None

    # Only one request owns sampling state (e.g. thinking-budget caches).
    # Expanded local positions reset for each path so penalties and bad
    # words can see that branch's history, never its siblings.
    processed = sampler.apply_sampling_params(
        logits,
        batch.expanded_idx_mapping,
        batch.idx_mapping[:1],
        batch.idx_mapping_np[:1],
        positions,
        input_ids,
        batch.expanded_local_pos,
        batch.seq_lens_cpu_upper_bound[:1].numpy(),
    )
    # Key noise by the original request seed and absolute position. The
    # selected node at this depth depends only on earlier target draws.
    draws = gumbel_sample(
        processed,
        batch.expanded_idx_mapping,
        sampler.sampling_states.temperature.gpu,
        sampler.sampling_states.seeds.gpu,
        positions,
        apply_temperature=False,
        is_drafting=False,
        use_fp64=sampler.use_fp64_gumbel,
    )
    num_rejected = input_ids.new_empty(1, dtype=torch.int32)
    sampled, num_sampled, winner = _walk_tree(
        input_ids.view(width, length), draws.view(width, length), num_rejected
    )
    if num_nans is not None:
        num_nans = num_nans.view(width, length).index_select(0, winner.view(1)).view(-1)

    output = SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=num_nans,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    return output, winner
