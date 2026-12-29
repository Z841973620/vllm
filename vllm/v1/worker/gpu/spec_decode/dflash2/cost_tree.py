# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cost-aware path selection for DFlash2's first-order candidate scores."""

import torch


def build_cost_tree(
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    step_ms: torch.Tensor,
    paths: torch.Tensor,
    widths: torch.Tensor,
) -> None:
    """Find nested optimal sets of 1..W full paths, then price the whole step.

    Each distinct nonempty prefix contributes its probability of being reached
    exactly once to expected accepted length. Given a parent, the first path
    through a child earns that edge plus the best suffix. Further paths through
    the child earn only *additional* suffix coverage. These marginal gains are
    nonincreasing, so merging the child lists by gain is optimal for every path
    budget. DFlash2 scores depend only on the immediately preceding candidate,
    allowing all prefixes ending in the same candidate to reuse a subproblem.

    The probabilities are a proxy for target draws. Only the target sampler
    decides acceptance. All output buffers are updated inside the draft graph.
    """
    batch, depth, _ = candidate_ids.shape
    width = paths.size(1)
    probs = scores.softmax(dim=-1, dtype=torch.float32)
    # Backpointers encode (child candidate, rank within its suffix list).
    # At the last edge each candidate offers exactly one path.
    gains, choices = probs[:, -1].topk(width, dim=-1)
    links = [choices]
    for level in range(depth - 2, -1, -1):
        gains[..., 0].add_(1.0)
        branches = probs[:, level, :, :, None] * gains[:, None, :, :]
        gains, choices = branches.flatten(2).topk(width, dim=-1)
        links.append(choices)

    # All root rows refer to the same anchor. Search the full measured curve,
    # since a CUDA graph bucket boundary can make step costs non-convex.
    if width > 1:
        advance = 1.0 + gains[:, 0].cumsum(dim=-1)
        widths.copy_((advance / step_ms).argmax(dim=1) + 1)
    else:
        widths.fill_(1)
    index = links[-1][:, 0]
    for level in range(depth):
        if level:
            index = links[-1 - level].reshape(batch, -1).gather(1, index)
        child = index if level == depth - 1 else index // width
        paths[:, :, level].copy_(candidate_ids[:, level].gather(1, child))
