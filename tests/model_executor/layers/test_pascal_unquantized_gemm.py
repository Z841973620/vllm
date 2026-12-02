# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm import _custom_ops  # noqa: F401 - load fake registrations
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.utils import default_unquantized_gemm
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.is_device_capability(60)),
    reason="requires GP100",
)


@pytest.mark.parametrize(
    "prefix,n,k",
    [
        ("mtp.fc", 1280, 10240),
        ("mtp.layers.0.self_attn.qkv_proj", 3584, 5120),
        ("mtp.layers.0.self_attn.o_proj", 5120, 1536),
        ("mtp.layers.0.mlp.gate_up_proj", 8704, 5120),
        ("mtp.layers.0.mlp.down_proj", 5120, 4352),
        ("model.layers.0.linear_attn.in_proj_ba", 24, 5120),
    ],
)
@torch.inference_mode()
def test_gp100_projection_graph_replay(prefix, n, k):
    torch.manual_seed(431)
    layer = torch.nn.Module()
    layer.prefix = prefix
    layer.has_bias = False
    layer.weight = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
    method = UnquantizedLinearMethod()
    method.process_weights_after_loading(layer)
    assert method._gemm_impl is not default_unquantized_gemm
    # The batch dimension remains symbolic at the custom op boundary. The
    # same exported graph can run either the optimized M=4 or stock M=7.
    compile_graphs = []

    def compile_graph(gm, example_inputs):
        compile_graphs.append(gm)
        return gm.forward

    run = torch.compile(
        lambda x: method.apply(layer, x),
        backend=compile_graph,
        dynamic=True,
        fullgraph=True,
    )
    x = torch.randn(4, k, device="cuda", dtype=torch.float16)
    run(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = run(x)
    x.normal_()
    graph.replay()
    stride = 127 if n > 24 else 1
    expected = x.cpu().float() @ layer.weight[::stride].cpu().float().T
    torch.testing.assert_close(
        y[:, ::stride].cpu().float(), expected, atol=0.005, rtol=0.001
    )
    z = torch.randn(7, k, device="cuda", dtype=torch.float16)
    torch.testing.assert_close(run(z), F.linear(z, layer.weight), atol=0, rtol=0)
    assert len(compile_graphs) == 1
    # Bias remains on the framework path even for optimized M and N/K.
    bias = torch.ones(n, device="cuda", dtype=torch.float16)
    torch.testing.assert_close(
        method.apply(layer, x, bias), F.linear(x, layer.weight, bias), atol=0, rtol=0
    )
    # An unaligned, contiguous input view remains valid with 16-byte loads.
    xs = torch.empty(k + 1, device="cuda", dtype=torch.float16)[1:].view(1, k)
    xs.copy_(x[:1])
    torch.testing.assert_close(
        method.apply(layer, xs), method.apply(layer, x[:1]), atol=0, rtol=0
    )
    if n == 24:
        torch.testing.assert_close(
            method.apply(layer, xs), F.linear(xs, layer.weight), atol=0, rtol=0
        )
    else:
        torch.testing.assert_close(
            method.apply(layer, xs)[:, ::127].cpu().float(),
            expected[:1],
            atol=0.005,
            rtol=0,
        )
    # A similarly sized projection in the target decoder must retain its backend.
    layer.prefix = "model.layers.0.mlp.down_proj"
    outside = UnquantizedLinearMethod()
    outside.process_weights_after_loading(layer)
    assert outside._gemm_impl is default_unquantized_gemm
