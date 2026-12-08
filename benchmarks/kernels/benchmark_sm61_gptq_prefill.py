# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare SM61 GPTQ prefill with isolated FP16 and FP32-compute cuBLAS.

By default this builds a benchmark-only BLAS comparison extension. Use
--production-only to validate the installed operator without building. Weights
come from the symmetric group128 CT TP4 checkpoint.
"""

import argparse
import json
import os
import runpy
import statistics
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from vllm import _custom_ops  # noqa: F401
from vllm.platforms import current_platform


def load_weights(args, helpers):
    mapping = json.loads((args.model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if args.projection == "gate_up":
        stems, row_parallel = ["0.mlp.gate_proj", "0.mlp.up_proj"], False
    elif args.projection == "down":
        stems, row_parallel = ["0.mlp.down_proj"], True
    else:
        stems, row_parallel = ["0.linear_attn.out_proj"], True
    packed, scales = (
        torch.cat(
            [
                helpers["load_shard"](
                    args.model, mapping, stem, key, args.rank, row_parallel
                )
                for stem in stems
            ]
        )
        for key in ("weight_packed", "weight_scale")
    )
    scales = scales.half()
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    codes = ((packed[:, :, None] >> shifts) & 15).flatten(1)
    # Match the existing reconstruct_exllama kernel's FP16 weight rounding.
    dense = ((codes.float() - 8) * scales.float().repeat_interleave(128, dim=1)).half()
    return packed, scales, dense


@torch.inference_mode()
def measure(args, helpers, packed, scales, dense, m):
    n, k = dense.shape
    host_x = torch.randn(m, k).half()
    rows = (
        torch.arange(n) if args.full_reference else torch.arange(0, n, max(1, n // 64))
    )
    reference = host_x.float() @ dense[rows].float().T
    x = host_x.cuda()
    quant_weight, zero, scale = helpers["device_weights"](packed, scales)
    variants = {
        "gptq_with_reconstruction": lambda: torch.ops._C.gptq_gemm(
            x, quant_weight, zero, scale, True, False, 4
        ),
    }
    if not args.production_only:
        weight = dense.T.contiguous().cuda()
        variants.update(
            {
                "hgemm_only": lambda: torch.ops.sm61_gptq_bench.gemm(x, weight, False),
                "gemmex_fp32_only": lambda: torch.ops.sm61_gptq_bench.gemm(
                    x, weight, True
                ),
            }
        )
    graphs, results = {}, {}
    for name, function in variants.items():
        for _ in range(2):
            result = function()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(args.calls):
                result = function()
        graph.replay()
        actual = result[:, rows.cuda()].cpu().float()
        error = actual - reference
        results[name] = {
            "relative_l2": float(error.norm() / reference.norm().clamp_min(1e-12)),
            "max_abs": float(error.abs().max()),
            "finite": bool(torch.isfinite(actual).all()),
        }
        if args.production_only and (
            not results[name]["finite"] or results[name]["relative_l2"] > 0.001
        ):
            raise AssertionError((args.projection, m, name, results[name]))
        graphs[name] = (graph, result)

    samples = {name: [] for name in variants}
    names = list(variants)
    for repeat in range(args.repeats):
        offset = repeat % len(names)
        for name in names[offset:] + names[:offset]:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            graphs[name][0].replay()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end) * 1000 / args.calls)
    for name, times in samples.items():
        print(
            json.dumps(
                {
                    "projection": args.projection,
                    "m": m,
                    "n": n,
                    "k": k,
                    "variant": name,
                    "reference_columns": rows.numel(),
                    "median_us": statistics.median(times),
                    **results[name],
                }
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(4), default=0)
    parser.add_argument(
        "--projection", choices=["gate_up", "down", "out"], default="gate_up"
    )
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[64, 256])
    parser.add_argument("--calls", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--build-directory", type=Path)
    parser.add_argument(
        "--production-only",
        action="store_true",
        help="Validate/time the installed GPTQ operator without building an extension",
    )
    parser.add_argument(
        "--full-reference",
        action="store_true",
        help="Compare every output column with the CPU FP32 reference",
    )
    args = parser.parse_args()
    if min(args.batch_sizes) <= 50 or min(args.calls, args.repeats) < 1:
        parser.error("batch sizes must exceed 50; calls/repeats must be positive")
    if not current_platform.is_cuda() or not current_platform.is_device_capability(61):
        parser.error("requires an SM61 GPU")
    torch.set_num_threads(2)
    torch.manual_seed(20261204)
    if not args.production_only:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "6.1"
        if args.build_directory is not None:
            args.build_directory.mkdir(parents=True, exist_ok=True)
        load(
            name="vllm_sm61_gptq_prefill_bench",
            sources=[str(Path(__file__).with_suffix(".cu"))],
            build_directory=(
                str(args.build_directory) if args.build_directory is not None else None
            ),
            extra_cuda_cflags=[
                "-O3",
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
            ],
            is_python_module=False,
        )
    helpers = runpy.run_path(str(Path(__file__).with_name("benchmark_pascal_gptq.py")))
    packed, scales, dense = load_weights(args, helpers)
    for m in args.batch_sizes:
        measure(args, helpers, packed, scales, dense, m)


if __name__ == "__main__":
    main()
