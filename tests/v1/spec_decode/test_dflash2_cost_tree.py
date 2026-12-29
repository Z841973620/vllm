# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import combinations, product

import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.dflash2.cost_tree import build_cost_tree


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_optimal_prefix_coverage_for_every_budget(depth):
    """Compare each nested path set to exhaustive search over full paths."""
    scores = torch.randn(3, depth, 3, 3, generator=torch.Generator().manual_seed(29))
    ids = torch.arange(3 * depth * 3).reshape(3, depth, 3) + 17
    costs = torch.tensor([30.0, 38.0, 46.0])
    paths = torch.empty((3, 3, depth), dtype=torch.int64)
    widths = torch.empty(3, dtype=torch.int32)
    build_cost_tree(ids, scores, costs, paths, widths)

    def advance(subset, mass):
        unique = {p[:i] for p in subset for i in range(depth + 1)}
        return sum(mass[p] for p in unique)

    for row, probs in enumerate(scores.double().softmax(-1)):
        # Each prefix earns its probability only once, even if several
        # different paths reach it. Token IDs differ from candidate indices.
        mass: dict[tuple[int, ...], float] = {(): 1.0}
        leaves = []
        for indices in product(range(3), repeat=depth):
            prefix: tuple[int, ...] = ()
            parent = 0
            for step, child in enumerate(indices):
                key = (*prefix, ids[row, step, child].item())
                mass[key] = mass[prefix] * probs[step, parent, child].item()
                prefix, parent = key, child
            leaves.append(prefix)

        selected = [tuple(path) for path in paths[row].tolist()]
        rates = []
        for w, cost in enumerate(costs.tolist(), 1):
            best = max(advance(c, mass) for c in combinations(leaves, w))
            assert advance(selected[:w], mass) == pytest.approx(best)
            rates.append(best / cost)
        assert widths[row].item() == rates.index(max(rates)) + 1


@pytest.mark.parametrize(
    ("costs", "width"),
    [([10, 14, 16], 1), ([10, 12, 15], 2), ([10, 14, 12], 3)],
)
def test_secondary_branch_can_fork_again(costs, width):
    # The third path is worth 0.38 * 0.47, more than the third root
    # child's entire contribution. A costly second width can be skipped.
    ids = torch.tensor([[[11, 12, 13], [21, 22, 23]]])
    root = [0.57, 0.38, 0.05]
    edges = [[0.99, 0.008, 0.002], [0.52, 0.47, 0.01], [0.7, 0.225, 0.075]]
    scores = torch.tensor([[[root] * 3, edges]]).log()
    paths = torch.empty((1, 3, 2), dtype=torch.int64)
    widths = torch.empty(1, dtype=torch.int32)
    build_cost_tree(ids, scores, torch.tensor(costs).float(), paths, widths)
    assert paths.tolist() == [[[11, 21], [12, 21], [12, 22]]]
    assert widths.item() == width


def test_single_path_can_prefer_a_less_likely_first_token():
    # 0.45 * (1 + 0.99) beats 0.55 * (1 + 0.5).
    ids = torch.tensor([[[1, 2], [3, 4]]])
    scores = torch.tensor([[[[0.55, 0.45]] * 2, [[0.5, 0.5], [0.01, 0.99]]]]).log()
    paths = torch.empty((1, 1, 2), dtype=torch.int64)
    widths = torch.empty(1, dtype=torch.int32)
    build_cost_tree(ids, scores, torch.tensor([30.0]), paths, widths)
    assert widths.item() == 1
    assert paths.tolist() == [[[2, 4]]]


def test_equal_throughput_prefers_fewer_paths():
    ids = torch.tensor([[[41, 42]]])
    scores = torch.zeros(1, 1, 2, 2)
    paths = torch.empty((1, 2, 1), dtype=torch.int64)
    widths = torch.empty(1, dtype=torch.int32)
    # Advance per millisecond is 1.5 / 3 == 2 / 4.
    build_cost_tree(ids, scores, torch.tensor([3.0, 4.0]), paths, widths)
    assert widths.item() == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cost_tree_replay_updates_paths_and_width():
    ids = torch.tensor([[[17, 18], [27, 28]]], device="cuda")
    scores = torch.tensor([[[[0.2, 0], [0.2, 0]], [[6, 0], [0, 6]]]], device="cuda")
    paths = torch.empty((1, 2, 2), dtype=torch.int64, device="cuda")
    widths = torch.empty(1, dtype=torch.int32, device="cuda")
    costs = torch.tensor([30.0, 38.0], device="cuda")
    build_cost_tree(ids, scores, costs, paths, widths)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        build_cost_tree(ids, scores, costs, paths, widths)
    graph.replay()
    assert widths.item() == 2 and paths.tolist() == [[[17, 27], [18, 28]]]
    scores[:, 0, :, 1].fill_(10)
    graph.replay()
    assert widths.item() == 1 and paths[0, 0].tolist() == [18, 28]
