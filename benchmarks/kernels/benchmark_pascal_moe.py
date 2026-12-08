# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the SM60 MTP MoE kernel with Triton at the 35B TP4 shape."""

import argparse
import json
import statistics
from pathlib import Path

import torch
from safetensors import safe_open

from vllm import _custom_ops  # noqa: F401
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts


def load_weights(model, rank):
    mapping = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    gate_up_key = "mtp.layers.0.mlp.experts.gate_up_proj"
    down_key = "mtp.layers.0.mlp.experts.down_proj"
    start, stop = rank * 128, (rank + 1) * 128
    with safe_open(
        str(model / mapping[gate_up_key]), framework="pt", device="cpu"
    ) as f:
        tensor = f.get_slice(gate_up_key)
        assert tensor.get_shape() == [256, 1024, 2048]
        w1 = torch.cat(
            (tensor[:, start:stop], tensor[:, 512 + start : 512 + stop]), dim=1
        )
    with safe_open(str(model / mapping[down_key]), framework="pt", device="cpu") as f:
        tensor = f.get_slice(down_key)
        assert tensor.get_shape() == [256, 2048, 512]
        w2 = tensor[:, :, start:stop]
    return w1.half().contiguous().cuda(), w2.half().contiguous().cuda()


@torch.inference_mode()
def measure(w1, w2, m, repeats):
    torch.manual_seed(783)
    x = torch.randn(m, 2048, device="cuda", dtype=torch.float16)
    x *= torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6).half()
    ids = torch.stack([torch.randperm(256, device="cuda")[:8] for _ in range(m)]).int()
    routing = torch.rand(m, 8, device="cuda")
    routing /= routing.sum(-1, keepdim=True)
    native_output = torch.empty_like(x)

    def native():
        torch.ops._C.pascal_mtp_moe(native_output, x, w1, w2, routing, ids)
        return native_output

    functions = (lambda: fused_experts(x, w1, w2, routing, ids), native)
    graphs, outputs = [], []
    for function in functions:
        for _ in range(3):
            output = function()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = function()
        graph.replay()
        outputs.append(output)
        graphs.append(graph)
    torch.accelerator.synchronize()
    reference, actual = [out.float().cpu() for out in outputs]
    relative = (actual - reference).norm() / reference.norm().clamp(min=1e-12)
    if not torch.isfinite(actual).all() or relative > 0.005:
        raise AssertionError(f"MoE result differs from Triton: relative L2={relative}")
    samples = [[], []]
    for repeat in range(repeats):
        for index in (0, 1) if repeat % 2 == 0 else (1, 0):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[index].replay()
            end.record()
            end.synchronize()
            samples[index].append(start.elapsed_time(end) * 1000)
    print(
        json.dumps(
            {
                "m": m,
                "triton_us": statistics.median(samples[0]),
                "native_us": statistics.median(samples[1]),
                "relative_l2": float(relative),
                "max_abs": float((actual - reference).abs().max()),
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(4), default=0)
    parser.add_argument("--repeats", type=int, default=21)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if torch.cuda.get_device_capability() not in ((6, 0), (6, 1)):
        parser.error("requires an SM60 or SM61 GPU")
    weights = load_weights(args.model, args.rank)
    for m in (1, 2, 4):
        measure(*weights, m, args.repeats)


if __name__ == "__main__":
    main()
