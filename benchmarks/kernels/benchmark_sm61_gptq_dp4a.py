# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental SM61 GPTQ W4A8/DP4A benchmark with real CT group128 TP4 weights.

Activation quantization is an additional approximation. Two residual A8 planes
are also approximate. Production vLLM dispatch and checkpoint files are unchanged.
The CPU self-test does not import Torch, initialize CUDA or build an extension.
"""

import argparse
import json
import math
import os
import random
import runpy
import statistics
import struct
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def shuffle_word(word):
    result = 0
    for pair in range(4):
        result |= ((word >> (8 * pair)) & 15) << (4 * pair)
        result |= ((word >> (8 * pair + 4)) & 15) << (16 + 4 * pair)
    return result


def unpack_signed4(shuffled):
    value = (
        (shuffled & 15)
        | ((shuffled >> 8) & 0xF00)
        | ((shuffled << 12) & 0xF0000)
        | ((shuffled << 4) & 0xF000000)
    )
    value = (((value | 0x80808080) - 0x08080808) ^ 0x80808080) & 0xFFFFFFFF
    return [
        ((value >> (8 * index)) & 255) - (256 if value & (128 << (8 * index)) else 0)
        for index in range(4)
    ]


def quantize_cpu(rows, block, planes):
    # Binary64 represents each FP32 * small-integer product exactly, so the
    # final f32 cast also models CUDA's single-rounded residual fmaf.
    m, k = len(rows), len(rows[0])
    values = [[[0] * k for _ in rows] for _ in range(planes)]
    scales = [[[0.0] * (k // block) for _ in rows] for _ in range(planes)]
    sums = [[[0] * (k // block) for _ in rows] for _ in range(planes)]
    for row in range(m):
        for start in range(0, k, block):
            residual = rows[row][start : start + block]
            for plane in range(planes):
                maximum = max(abs(x) for x in residual)
                scale = f32(maximum * f32(1 / 127))
                inverse = f32(127 / maximum) if maximum else 0.0
                quantized = [
                    max(-127, min(127, round(f32(x * inverse)))) for x in residual
                ]
                values[plane][row][start : start + block] = quantized
                scales[plane][row][start // block] = scale
                sums[plane][row][start // block] = sum(quantized)
                residual = [f32(x - q * scale) for x, q in zip(residual, quantized)]
    return values, scales, sums


def cpu_self_test():
    rng = random.Random(20261204)
    words = [value << (lane * 4) for lane in range(8) for value in range(16)]
    words += [rng.getrandbits(32) for _ in range(1024)]
    cases = 0
    for raw in words:
        shuffled = shuffle_word(raw)
        signed = unpack_signed4(shuffled) + unpack_signed4(shuffled >> 8)
        original = [(raw >> (4 * lane)) & 15 for lane in range(8)]
        assert signed == [q - 8 for q in original]
        activation = [rng.randint(-127, 127) for _ in range(8)]
        for zero in range(17):
            corrected = sum(q * a for q, a in zip(signed, activation))
            corrected += (8 - zero) * sum(activation)
            assert corrected == sum(
                (q - zero) * a for q, a in zip(original, activation)
            )
            cases += 1
    rows = [
        [0.0] * 128
        + [
            struct.unpack("<e", struct.pack("<e", rng.gauss(0, 2)))[0]
            for _ in range(128)
        ]
        for _ in range(4)
    ]
    rows[0][128:132] = [65504.0, -65504.0, 2**-24, -(2**-24)]
    for block in (32, 128):
        values, scales, sums = quantize_cpu(rows, block, 2)
        for plane in range(2):
            for row in range(4):
                assert values[plane][row][:128] == [0] * 128
                for group in range(256 // block):
                    q = values[plane][row][group * block : (group + 1) * block]
                    assert sums[plane][row][group] == sum(q)
                    assert all(-127 <= value <= 127 for value in q)
                    assert math.isfinite(scales[plane][row][group])
    print(json.dumps({"cpu_self_test": "passed", "integer_cases": cases}))


def reconstruction(quantized, block):
    values, scales, sums = [tensor.cpu() for tensor in quantized]
    assert torch.equal(
        values.int().view(*scales.shape, block).sum(-1, dtype=torch.int32), sums
    )
    assert int(values.int().abs().max()) <= 127
    xhat = (
        (values.double() * scales.double().repeat_interleave(block, dim=-1))
        .sum(0)
        .float()
    )
    return xhat, values, scales, sums


def error_stats(actual, reference):
    delta = actual.float() - reference.float()
    return {
        "relative_l2": float(delta.norm() / reference.norm().clamp_min(1e-12)),
        "max_abs": float(delta.abs().max()),
        "finite": bool(torch.isfinite(actual).all()),
    }


def validate_kernels(ops):
    rng = torch.Generator().manual_seed(20261204)
    k, n = 256, 520
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    raw = torch.randint(
        -(2**31), 2**31 - 1, (k // 8, n), generator=rng, dtype=torch.int32
    )
    zeros = torch.randint(0, 16, (2, n), generator=rng, dtype=torch.int32)
    scales = (torch.rand(2, n, generator=rng) / 256 + 2**-12).half()
    codes = ((raw[:, :, None] >> shifts) & 15).permute(0, 2, 1).reshape(k, n)
    weight = raw.cuda()
    torch.ops._C.gptq_shuffle(weight, 4)
    device_zeros = (
        (zeros.view(2, n // 8, 8) << shifts).sum(-1, dtype=torch.int32).cuda()
    )
    device_scales = scales.cuda()
    count = 0
    for m in (1, 4):
        host_x = torch.randn(m, k, generator=rng).half()
        host_x[:, :128] = 0
        host_x[0, 128:132] = torch.tensor([65504, -65504, 2**-24, -(2**-24)])
        x = host_x.cuda()
        for block in (32, 128):
            for planes in (1, 2):
                quantized = ops.quantize(x, block, planes)
                xhat, _, _, _ = reconstruction(quantized, block)
                for v2 in (False, True):
                    w = (
                        codes - (zeros + int(not v2)).repeat_interleave(128, 0)
                    ).float()
                    w *= scales.float().repeat_interleave(128, 0)
                    reference = xhat @ w
                    actual = (
                        ops.matmul(
                            *quantized, weight, device_zeros, device_scales, block, v2
                        )
                        .cpu()
                        .float()
                    )
                    stats = error_stats(actual, reference)
                    if not stats["finite"] or stats["relative_l2"] > 0.001:
                        raise AssertionError((m, block, planes, v2, stats))
                    count += 1
    print(json.dumps({"gpu_contract_cases": count, "status": "passed"}), flush=True)


def load_projection(args, helpers, projection):
    mapping = json.loads((args.model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if projection == "gate_up":
        stems, row_parallel = ["0.mlp.gate_proj", "0.mlp.up_proj"], False
    elif projection == "down":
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
    return packed, scales.half()


def capture(function, calls):
    for _ in range(2):
        result = function()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            result = function()
    graph.replay()
    return graph, result


def measure(args, helpers, ops, projection, packed, scales, m):
    n, k = packed.size(0), packed.size(1) * 8
    rng = torch.Generator().manual_seed(args.seed)
    host_x = torch.randn(m, k, generator=rng)
    host_x *= torch.rsqrt(host_x.square().mean(-1, keepdim=True) + 1e-6)
    host_x = host_x.half()
    x = host_x.cuda()
    weight, zero, scale = helpers["device_weights"](packed, scales)
    functions = {
        "w4a16": lambda: torch.ops._C.gptq_gemm(x, weight, zero, scale, True, False, 4)
    }
    configs, host_inputs = [], [host_x.float()]
    for block in args.act_blocks:
        for planes in args.planes:
            label = f"b{block}_p{planes}"
            quantized = ops.quantize(x, block, planes)
            xhat, q_cpu, s_cpu, _ = reconstruction(quantized, block)
            q_ref, s_ref, _ = quantize_cpu(host_x.float().tolist(), block, planes)
            q_delta = (q_cpu.int() - torch.tensor(q_ref, dtype=torch.int32)).abs()
            torch.testing.assert_close(s_cpu, torch.tensor(s_ref), rtol=2e-6, atol=0)
            if int(q_delta.max()) > 1:
                raise AssertionError(
                    "activation quantization differs from CPU reference"
                )
            host_inputs.append(xhat)
            configs.append(
                {
                    "label": label,
                    "block": block,
                    "planes": planes,
                    "quant_code_mismatches": int(q_delta.count_nonzero()),
                    "activation_error": error_stats(xhat, host_x.float()),
                }
            )
            functions[label + "_quant"] = lambda b=block, p=planes: ops.quantize(
                x, b, p
            )
            functions[label + "_dot_reduce"] = lambda q=quantized, b=block: ops.matmul(
                *q, weight, zero, scale, b, False
            )
            functions[label + "_total"] = lambda b=block, p=planes: ops.forward(
                x, weight, zero, scale, b, p, False
            )
    references = helpers["reference_output"](
        packed, scales, torch.cat(host_inputs)
    ).split(m)
    graphs = {name: capture(fn, args.calls) for name, fn in functions.items()}
    torch.accelerator.synchronize()
    baseline = graphs["w4a16"][1].cpu().float()
    samples = {name: [] for name in functions}
    names = list(functions)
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
    medians = {name: statistics.median(times) for name, times in samples.items()}
    for config, quant_reference in zip(configs, references[1:]):
        label = config["label"]
        actual = graphs[label + "_total"][1].cpu().float()
        implementation_error = error_stats(actual, quant_reference)
        if (
            not implementation_error["finite"]
            or implementation_error["relative_l2"] > 0.001
        ):
            raise AssertionError((label, implementation_error))
        print(
            json.dumps(
                {
                    "projection": projection,
                    "m": m,
                    "n": n,
                    "k": k,
                    **config,
                    "w4a16_us": medians["w4a16"],
                    "quant_us": medians[label + "_quant"],
                    "dot_reduce_us": medians[label + "_dot_reduce"],
                    "total_us": medians[label + "_total"],
                    "total_speedup": medians["w4a16"] / medians[label + "_total"],
                    "w4a16_error": error_stats(baseline, references[0]),
                    "dp4a_error": error_stats(actual, references[0]),
                    "activation_only_output_error": error_stats(
                        quant_reference, references[0]
                    ),
                    "implementation_error": implementation_error,
                    "vs_w4a16": error_stats(actual, baseline),
                }
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-self-test", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--rank", choices=range(4), type=int, default=0)
    parser.add_argument(
        "--batch-sizes", nargs="+", type=int, choices=[1, 4], default=[1, 4]
    )
    parser.add_argument(
        "--act-blocks", nargs="+", type=int, choices=[32, 128], default=[32]
    )
    parser.add_argument("--planes", nargs="+", type=int, choices=[1, 2], default=[1])
    parser.add_argument(
        "--projections",
        nargs="+",
        choices=["gate_up", "down", "out"],
        default=["gate_up", "down", "out"],
    )
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--calls", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--build-directory", type=Path)
    parser.add_argument("--skip-kernel-check", action="store_true")
    args = parser.parse_args()
    if args.cpu_self_test:
        cpu_self_test()
        return
    if args.model is None or min(args.calls, args.repeats) < 1:
        parser.error("--model is required and calls/repeats must be positive")
    global torch
    import torch
    from torch.utils.cpp_extension import load

    import vllm
    from vllm import _custom_ops  # noqa: F401
    from vllm.platforms import current_platform

    if not current_platform.is_cuda() or not current_platform.is_device_capability(61):
        parser.error("requires SM61")
    torch.set_num_threads(2)
    os.environ["TORCH_CUDA_ARCH_LIST"] = "6.1"
    if args.build_directory:
        args.build_directory.mkdir(parents=True, exist_ok=True)
    load(
        name="vllm_sm61_gptq_dp4a_bench",
        sources=[str(Path(__file__).with_suffix(".cu"))],
        build_directory=str(args.build_directory) if args.build_directory else None,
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
    ops = torch.ops.sm61_gptq_dp4a
    print(json.dumps({"vllm": vllm.__version__, "path": vllm.__file__}), flush=True)
    with torch.inference_mode():
        if not args.skip_kernel_check:
            validate_kernels(ops)
        for projection in args.projections:
            packed, scales = load_projection(args, helpers, projection)
            for m in args.batch_sizes:
                measure(args, helpers, ops, projection, packed, scales, m)


if __name__ == "__main__":
    main()
