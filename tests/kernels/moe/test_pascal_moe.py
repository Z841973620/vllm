# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM60 MTP MoE: routing, FP16 stage boundaries and captured replay."""

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm import _custom_ops  # noqa: F401
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_cuda()
        and current_platform.get_device_capability() in ((6, 0), (6, 1))
    ),
    reason="requires SM60 or SM61",
)


@pytest.fixture(scope="module")
def weights():
    generator = torch.Generator(device="cuda").manual_seed(781)
    w1 = (
        torch.randn(
            256, 256, 2048, generator=generator, device="cuda", dtype=torch.float16
        )
        * 0.02
    )
    w2 = (
        torch.randn(
            256, 2048, 128, generator=generator, device="cuda", dtype=torch.float16
        )
        * 0.02
    )
    return w1, w2


def inputs(m, dtype):
    generator = torch.Generator(device="cuda").manual_seed(782)
    x = torch.randn(m, 2048, generator=generator, device="cuda", dtype=torch.float16)
    # Include repeated experts, both endpoints and different token assignments.
    ids = torch.tensor([0, 255, 7, 42, 7, 128, 1, 254], device="cuda", dtype=dtype)
    ids = (ids[None, :] + torch.arange(m, device="cuda")[:, None] * 13) % 256
    routing = torch.arange(1, 9, device="cuda", dtype=torch.float32).repeat(m, 1)
    routing /= routing.sum(dim=1, keepdim=True)
    return x, routing, ids.to(dtype)


def reference(x, w1, w2, routing, ids):
    m = x.shape[0]
    selected = ids.flatten().clamp(0, 255).long()
    w1_cpu = w1[selected].cpu().float()
    w2_cpu = w2[selected].cpu().float()
    x_cpu = x.cpu().float().repeat_interleave(8, dim=0)
    projected = torch.bmm(w1_cpu, x_cpu[:, :, None]).squeeze(-1).half()
    gate, up = projected.chunk(2, dim=1)
    silu = (gate.float() / (1 + torch.exp(-gate.float()))).half()
    activated = (silu.float() * up.float()).half()
    down = torch.bmm(w2_cpu, activated.float()[:, :, None]).squeeze(-1)
    partials = (down * routing.cpu().flatten()[:, None]).half().view(m, 8, 2048)
    valid = ((ids >= 0) & (ids < 256)).cpu()
    partials.masked_fill_(~valid[:, :, None], 0)
    result = torch.zeros(m, 2048, device="cpu", dtype=torch.float32)
    for slot in range(8):
        result += partials[:, slot].float()
    return result.half()


@pytest.mark.parametrize("m", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_mtp_moe_graph_replay_matches_staged_reference(weights, m, dtype):
    w1, w2 = weights
    x, routing, ids = inputs(m, dtype)
    output = torch.empty_like(x)
    torch.ops._C.pascal_mtp_moe(output, x, w1, w2, routing, ids)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops._C.pascal_mtp_moe(output, x, w1, w2, routing, ids)
    x.normal_()
    ids.add_(31).remainder_(256)
    graph.replay()
    expected = reference(x, w1, w2, routing, ids)
    torch.testing.assert_close(output.cpu(), expected, atol=0.001, rtol=0.01)
    assert torch.isfinite(output).all()


@torch.inference_mode()
def test_mtp_moe_masks_invalid_ids_and_accepts_unaligned_input(weights):
    w1, w2 = weights
    x, routing, ids = inputs(1, torch.int32)
    shifted = torch.empty(2049, device="cuda", dtype=torch.float16)[1:].view(1, 2048)
    shifted.copy_(x)
    ids[0, 0], ids[0, 1] = -1, 256
    output = torch.full_like(x, float("nan"))
    torch.ops._C.pascal_mtp_moe(output, shifted, w1, w2, routing, ids)
    torch.testing.assert_close(
        output.cpu(), reference(x, w1, w2, routing, ids), atol=0.001, rtol=0.01
    )


@pytest.mark.parametrize("m", [1, 3])
@torch.inference_mode()
def test_mtp_moe_modular_dispatch_and_batch_fallback(weights, monkeypatch, m):
    w1, w2 = weights
    x, routing, ids = inputs(m, torch.int32)
    experts = TritonExperts(
        make_dummy_moe_config(
            num_experts=256,
            experts_per_token=8,
            hidden_dim=2048,
            intermediate_size=128,
            in_dtype=torch.float16,
        ),
        FUSED_MOE_UNQUANTIZED_CONFIG,
    )
    output = torch.empty_like(x)
    workspace1 = torch.empty(m * 8 * 2048, device="cuda", dtype=torch.float16)
    workspace2 = torch.empty_like(workspace1)
    native = torch.ops._C.pascal_mtp_moe
    calls = []

    def counted(*args):
        calls.append(True)
        return native(*args)

    monkeypatch.setattr(torch.ops._C, "pascal_mtp_moe", counted)
    experts.apply(
        output,
        x,
        w1,
        w2,
        routing,
        ids,
        MoEActivation.SILU,
        256,
        None,
        None,
        None,
        workspace1,
        workspace2,
        None,
        False,
    )
    # Default-device TorchFunctionMode can re-enter the Python wrapper.
    assert bool(calls) == (m == 1)
    torch.testing.assert_close(
        output.cpu(), reference(x, w1, w2, routing, ids), atol=0.001, rtol=0.01
    )
