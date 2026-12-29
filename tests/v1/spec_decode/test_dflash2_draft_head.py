# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.dflash2.draft_head import DraftHead


def _inputs(device):
    weight = torch.zeros((256, 128), dtype=torch.bfloat16, device=device)
    # Two swapped rows round to the same FP8 value. The original BF16
    # projection must recover their order. A larger padded row is invalid.
    weight[2, 0], weight[3, 0], weight[5, 0] = 1.0, 1.0078125, 0.5
    weight[7, 1], weight[9, 1] = 2.0, 1.5
    weight[255, :2] = 4.0
    head = SimpleNamespace(
        tp_size=1,
        weight=weight,
        shard_indices=SimpleNamespace(num_added_elements=0, org_vocab_start_index=0),
    )
    processor = SimpleNamespace(
        org_vocab_size=255, head_dtype=None, scale=1.25, soft_cap=2.0
    )
    return head, processor


def test_draft_head_rejects_partial_vocab_or_undersized_shortlist():
    head, processor = _inputs("cpu")
    with pytest.raises(ValueError, match="selector_top_k"):
        DraftHead(head, processor, 8, shortlist=4)
    head.tp_size = 2
    with pytest.raises(ValueError, match="TP1"):
        DraftHead(head, processor, 2)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or torch.cuda.get_device_capability() < (8, 9),
    reason="requires CUDA FP8",
)
@pytest.mark.parametrize("rows", [3, 4])
@pytest.mark.parametrize("head_format", ["fp8", "nvfp4"])
def test_draft_head_rescores_without_mutating_target_on_graph_replay(rows, head_format):
    if head_format == "nvfp4" and torch.cuda.get_device_capability() < (10, 0):
        pytest.skip("requires CUDA NVFP4")
    head, processor = _inputs("cuda")
    original = head.weight.clone()
    screen = DraftHead(head, processor, 2, shortlist=64, head_format=head_format)
    x = head.weight.new_zeros((rows, 128))
    x[:, 0] = 1.0
    screen(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids, scores = screen(x)

    for col, expected in [(0, [3, 2]), (1, [7, 9])]:
        x.zero_()
        x[:, col] = 1.0
        # Padding of an unrelated sequence must not change valid rows.
        x[-1, col] = 1e8
        graph.replay()
        assert ids.dtype == torch.int64 and scores.dtype == torch.float32
        assert ids.tolist() == [expected] * rows
        ref = (x @ original.t())[:, expected].float() * processor.scale
        ref = (ref / processor.soft_cap).tanh() * processor.soft_cap
        torch.testing.assert_close(scores, ref)
    assert torch.equal(head.weight, original)
