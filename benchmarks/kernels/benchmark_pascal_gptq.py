# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time GP100 GPTQ CUDA graph replay with real TP4 weights from Qwen3.8-27B."""

import argparse
import json
import statistics
from functools import partial
from pathlib import Path

import torch
from safetensors import safe_open


def load_shard(model_dir, weight_map, projection, parameter, rank):
    key = f"model.language_model.layers.0.mlp.{projection}_proj.{parameter}"
    with safe_open(model_dir / weight_map[key], framework="pt") as handle:
        tensor = handle.get_slice(key)
        n, cols = tensor.get_shape()
        if projection == "down":
            return tensor[:, rank * (cols // 4) : (rank + 1) * (cols // 4)].contiguous()
        return tensor[rank * (n // 4) : (rank + 1) * (n // 4)]


def replay_us(run, calls, repeats):
    for _ in range(3):
        run()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            run()
    graph.replay()
    torch.accelerator.synchronize()
    times = []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(1000 * begin.elapsed_time(end) / calls)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(4), default=0)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--library", type=Path, help="Use a specific built _C library")
    parser.add_argument("--calls", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if args.library:
        torch.ops.load_library(str(args.library.resolve(strict=True)))
    else:
        from vllm import _custom_ops  # noqa: F401

    torch.manual_seed(20261203)
    torch.set_num_threads(2)
    weight_map = json.loads((args.model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    for name, projections in [
        ("gate", ["gate"]),
        ("gate_up", ["gate", "up"]),
        ("down", ["down"]),
    ]:
        packed, scales = (
            torch.cat(
                [
                    load_shard(args.model, weight_map, proj, key, args.rank)
                    for proj in projections
                ]
            )
            for key in ("weight_packed", "weight_scale")
        )
        scales = scales.half()
        n, k = packed.shape[0], packed.shape[1] * 8
        batches = [torch.randn(m, k).half() for m in args.batch_sizes]
        inputs = torch.cat(batches).float()
        expected = torch.empty(inputs.size(0), n)
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        # Unpack in output-column blocks to bound CPU reference memory.
        for start in range(0, n, 512):
            stripe = slice(start, start + 512)
            codes = ((packed[stripe, :, None] >> shifts) & 15).flatten(1)
            weights = (codes.float() - 8) * scales[stripe].float().repeat_interleave(
                128, 1
            )
            expected[:, stripe] = inputs @ weights.T

        weight = packed.T.contiguous().cuda()
        scale = scales.T.contiguous().cuda()
        zero = torch.full(
            (k // 128, n // 8), 0x77777777, device="cuda", dtype=torch.int32
        )
        torch.ops._C.gptq_shuffle(weight, 4)
        for host_x, ref in zip(batches, expected.split(args.batch_sizes)):
            m = host_x.size(0)
            x = host_x.cuda()

            run = partial(
                torch.ops._C.gptq_gemm, x, weight, zero, scale, True, False, 4
            )

            median_us = replay_us(run, args.calls, args.repeats)
            error = run().cpu().float() - ref
            print(
                json.dumps(
                    dict(
                        projection=name,
                        m=m,
                        k=k,
                        n=n,
                        median_us=median_us,
                        relative_l2=(error.norm() / ref.norm()).item(),
                        max_abs=error.abs().max().item(),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
