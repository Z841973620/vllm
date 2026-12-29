# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.dflash2 import verification


@pytest.mark.parametrize(
    ("draws", "tokens", "count", "winner"),
    [
        # The last row could match its entire path with its own draws. It
        # cannot override the single draw at the root.
        ([[9, 2, 8], [1, 3, 8], [4, 5, 8]], [9, -1, -1], 1, 0),
        # A discarded sibling cannot rejoin on a matching suffix.
        ([[1, 5, 8], [1, 3, 8], [4, 5, 8]], [1, 5, -1], 2, 0),
        # Switch paths on the second edge and take that leaf's bonus.
        ([[1, 3, 8], [1, 2, 7], [4, 5, 8]], [1, 3, 7], 3, 1),
        # Switch at the root and reject the second edge.
        ([[4, 2, 8], [1, 3, 7], [4, 6, 8]], [4, 6, -1], 2, 2),
    ],
)
def test_walk_uses_one_target_draw_per_prefix(draws, tokens, count, winner):
    paths = torch.tensor([[0, 1, 2], [0, 1, 3], [0, 4, 5]], dtype=torch.int32)
    sampled, num_sampled, selected = verification._walk_tree(paths, torch.tensor(draws))
    assert sampled.tolist() == [tokens]
    assert num_sampled.tolist() == [count]
    assert num_sampled.dtype == torch.int32
    assert selected.ndim == 0 and selected.dtype == torch.int64
    assert selected.item() == winner


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("depth", [3, 4])
def test_walk_kernel_matches_reference_at_every_rejection(width, depth):
    # Each accepted edge discards the first surviving row until only the
    # final sibling remains. All other draws disagree with the chosen row.
    length = depth + 1
    paths = torch.ones((width, length), dtype=torch.int32)
    for row in range(width - 1):
        paths[row, row + 1] = 2
    gpu_paths = paths.cuda()
    rejected = torch.empty(1, dtype=torch.int32, device="cuda")
    for accepted in range(length):
        draws = torch.arange(101, 101 + width * length).view(width, length)
        for step in range(accepted):
            draws[min(step, width - 1), step] = 1
        if accepted < depth:
            draws[min(accepted, width - 1), accepted] = 0
        expected = verification._walk_tree_reference(paths, draws)
        actual = verification._walk_tree(gpu_paths, draws.cuda(), rejected)
        torch.testing.assert_close(tuple(t.cpu() for t in actual), expected)
        assert rejected.item() == depth - accepted


def test_verify_tree_uses_original_request_and_branch_local_history(monkeypatch):
    ids = torch.tensor([8, 1, 2, 8, 3, 4, -1], dtype=torch.int32)
    pos = torch.tensor([6, 7, 8, 6, 7, 8, -1])
    batch = SimpleNamespace(
        num_reqs=2,
        num_tokens=6,
        input_ids=ids,
        positions=pos,
        idx_mapping=torch.tensor([2, 2]),
        idx_mapping_np=np.array([2, 2]),
        expanded_idx_mapping=torch.full((6,), 2),
        expanded_local_pos=torch.tensor([0, 1, 2, 0, 1, 2]),
        seq_lens_cpu_upper_bound=torch.tensor([9, 9]),
    )
    temperature = torch.tensor([1.0, 1.0, 0.5])
    seeds = torch.tensor([20, 21, 22])

    def process(
        logits, expanded, indices, indices_np, positions, inputs, local, lengths
    ):
        assert expanded.tolist() == [2] * 6
        assert indices.tolist() == indices_np.tolist() == [2]
        assert lengths.tolist() == [9]
        assert torch.equal(inputs, ids[:6])
        assert torch.equal(positions, pos[:6])
        assert local.tolist() == [0, 1, 2] * 2
        return logits + 1

    sampler = SimpleNamespace(
        apply_sampling_params=process,
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(gpu=temperature),
            seeds=SimpleNamespace(gpu=seeds),
        ),
        compute_nans=True,
        use_fp64_gumbel=True,
    )

    def draw(logits, mapping, temp, seed, positions, **kwargs):
        assert torch.all(logits == 1)
        assert mapping.tolist() == [2] * 6
        assert temp is temperature and seed is seeds
        assert torch.equal(positions, pos[:6])
        assert kwargs == dict(apply_temperature=False, is_drafting=False, use_fp64=True)
        return torch.tensor([3, 2, 9, 3, 5, 6])

    monkeypatch.setattr(verification, "gumbel_sample", draw)
    monkeypatch.setattr(verification, "get_num_nans", lambda _: torch.arange(6))
    output, selected = verification.verify_tree(sampler, torch.zeros(6, 10), batch)
    assert selected.item() == 1
    assert output.sampled_token_ids.tolist() == [[3, 5, -1]]
    assert output.sampled_token_ids.dtype == torch.int64
    assert output.num_sampled.tolist() == [2]
    assert output.num_rejected.tolist() == [1]
    assert output.num_rejected.dtype == torch.int32
    assert output.num_nans is not None
    assert output.num_nans.tolist() == [3, 4, 5]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_verify_tree_matches_seeded_target_steps(temperature):
    # Construct a second branch from actual per-position target draws. The
    # alternative must win even if the other leaf has a different bonus.
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(81)
    target = torch.randn(3, 1031, generator=rng, device=device)
    temps = torch.tensor([0.0, temperature], device=device)
    seeds = torch.tensor([0, 12345], device=device)
    mapping = torch.ones(3, device=device, dtype=torch.int64)
    positions = torch.arange(417, 420, device=device)
    reference = torch.cat(
        [
            verification.gumbel_sample(
                target[i : i + 1],
                mapping[:1],
                temps,
                seeds,
                positions[i : i + 1],
                apply_temperature=False,
                is_drafting=False,
            )
            for i in range(3)
        ]
    )
    inputs = torch.empty((2, 3), dtype=torch.int32, device=device)
    inputs[:, 0] = 7
    inputs[:, 1:] = reference[:2]
    inputs[0, 2] = (inputs[0, 2] + 1) % target.shape[-1]
    logits = target.repeat(2, 1)
    logits[2].fill_(-torch.inf)
    logits[2, (reference[2].item() + 1) % target.shape[-1]] = 0
    batch = SimpleNamespace(
        num_reqs=2,
        num_tokens=6,
        input_ids=inputs.flatten(),
        positions=positions.repeat(2),
        idx_mapping=mapping[:2],
        idx_mapping_np=np.array([1, 1]),
        expanded_idx_mapping=mapping.repeat(2),
        expanded_local_pos=torch.arange(3, device=device).repeat(2),
        seq_lens_cpu_upper_bound=torch.tensor([420, 420], device="cpu"),
    )
    sampler = SimpleNamespace(
        apply_sampling_params=lambda x, *args: x,
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(gpu=temps), seeds=SimpleNamespace(gpu=seeds)
        ),
        compute_nans=False,
        use_fp64_gumbel=False,
    )
    output, winner = verification.verify_tree(sampler, logits, batch)
    assert winner.item() == 1
    assert torch.equal(output.sampled_token_ids[0], reference)
    assert output.num_sampled.item() == 3 and output.num_rejected.item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_walk_replays_with_new_winner_without_host_sync():
    paths = torch.tensor([[8, 1], [8, 2]], dtype=torch.int32, device="cuda")
    draws = torch.tensor([[1, 3], [1, 4]], device="cuda")
    verification._walk_tree(paths, draws)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sampled, count, winner = verification._walk_tree(paths, draws)
    for token, expected in ((1, [1, 3]), (2, [2, 4]), (9, [9, -1])):
        draws[:, 0].fill_(token)
        graph.replay()
        assert sampled.tolist() == [expected]
        assert count.item() == (1 if token == 9 else 2)
        assert winner.item() == (1 if token == 2 else 0)
