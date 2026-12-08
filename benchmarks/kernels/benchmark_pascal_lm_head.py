# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark a Qwen FP16 LM-head shard on GP100 using normalized synthetic inputs."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from vllm import _custom_ops  # noqa: F401 - load the CUDA operator


def load_inputs(directory, rank, device):
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    mapping = index["weight_map"]

    def read(key, rows=None):
        with safe_open(
            str(directory / mapping[key]), framework="pt", device="cpu"
        ) as f:
            tensor = f.get_tensor(key) if rows is None else f.get_slice(key)[rows]
            return tensor.half()

    weight = read("lm_head.weight", slice(rank * 62080, (rank + 1) * 62080))
    gains = 1.0 + read("model.language_model.norm.weight").float()
    generator = torch.Generator().manual_seed(31787)
    activations = torch.randn(16, weight.shape[1], generator=generator)
    activations *= torch.rsqrt(activations.square().mean(dim=-1, keepdim=True) + 1e-6)
    activations = (activations * gains).half()
    reference = torch.cat(
        [activations.float() @ chunk.float().T for chunk in weight.split(1024)], dim=1
    )
    return activations.to(device), weight.to(device), reference


@torch.inference_mode()
def measure(activations, weight, reference, repeats):
    variants = (F.linear, torch.ops._C.pascal_lm_head)
    graphs = []
    for function in variants:
        for _ in range(3):
            result = function(activations, weight)
        actual = result.cpu().float()
        error = (actual - reference).norm() / reference.norm()
        print(
            f"{function}: relative_L2={error:.6g}, "
            f"max_abs={(actual - reference).abs().max():.6g}, "
            f"top1_agreement={(actual.argmax(1) == reference.argmax(1)).sum()}"
            f"/{len(activations)}"
        )
        if not torch.isfinite(actual).all() or error > 0.002:
            raise AssertionError("Projection differs from independent FP32 reference")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = function(activations, weight)
        graphs.append((graph, result))

    samples = [[], []]
    for i in range(repeats):
        for variant in (0, 1) if i % 2 == 0 else (1, 0):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[variant][0].replay()
            end.record()
            end.synchronize()
            samples[variant].append(1000 * start.elapsed_time(end))
    print(
        f"M={len(activations)}: F.linear {statistics.median(samples[0]):.1f} us, "
        f"pascal_lm_head {statistics.median(samples[1]):.1f} us"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rank", choices=range(4), type=int, default=0)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if torch.cuda.get_device_capability() not in ((6, 0), (6, 1)):
        parser.error("requires an SM60 or SM61 GPU")
    x, weight, reference = load_inputs(args.model, args.rank, torch.device("cuda"))
    for m in (1, 2, 4, 8, 16):
        measure(x[:m], weight, reference[:m], args.repeats)


if __name__ == "__main__":
    main()
