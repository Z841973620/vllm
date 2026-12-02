# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run Pascal W4A16 CUDA ops against independent CPU unpacking and FP32 matmul."""

import argparse
import json
import struct
from pathlib import Path

import torch


def dense_slice(directory, projection, rank):
    stem = "model.language_model.layers.0.mlp." + projection
    weight_map = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def read(suffix, dtype):
        key = stem + "." + suffix
        with (directory / weight_map[key]).open("rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            metadata = json.loads(f.read(size))[key]
            n, cols = metadata["shape"]
            # Select 256 outputs from one column-parallel rank, or the first
            # 256 output rows and the rank's K partition for the down projection.
            row = rank * (n // 4) if projection != "down_proj" else 0
            row_bytes = cols * dtype.itemsize
            f.seek(8 + size + metadata["data_offsets"][0] + row * row_bytes)
            raw = bytearray(f.read(256 * row_bytes))
        sample = torch.frombuffer(raw, dtype=dtype).view(256, cols)
        return (
            sample.chunk(4, dim=1)[rank].contiguous()
            if projection == "down_proj"
            else sample
        )

    return read("weight_packed", torch.int32), read(
        "weight_scale", torch.bfloat16
    ).half()


def decode(packed, scales):
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    codes = ((packed.unsqueeze(-1) >> shifts) & 15).flatten(-2)
    return (codes.float() - 8) * scales.float().repeat_interleave(128, dim=-1)


def check(name, result, ref, *, exact=False):
    actual = result.detach().cpu().float()
    reference = ref.float()
    error = actual - reference
    relative = (error.norm() / reference.norm().clamp_min(1e-12)).item()
    maximum = error.abs().max().item()
    print(f"{name}: relative_L2={relative:.6g}, max_abs={maximum:.6g}", flush=True)
    if exact:
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    elif not (relative < 0.03 and maximum < 0.12 * reference.abs().max().item()):
        raise AssertionError(f"incorrect result in {name}")


def test_dense(model, device, projection):
    packed, scales = dense_slice(model, projection, rank=2)
    reference = decode(packed, scales)
    n, k = reference.shape
    weight = packed.t().contiguous().to(device)
    scale = scales.t().contiguous().to(device)
    zeros = torch.full((k // 128, n // 8), 0x77777777, dtype=torch.int32, device=device)
    torch.ops._C.gptq_shuffle(weight, 4)

    def gemm(x):
        return torch.ops._C.gptq_gemm(
            x.to(device), weight, zeros, scale, True, False, 4
        )

    # Exhaust all nibble lanes at multiple group boundaries; M=64 also
    # exercises reconstructed weights and cuBLAS instead of direct Exllama.
    for m in (8, 64):
        indices = torch.tensor(
            [g + j for g in (0, 128, k // 2, k - 128) for j in range(8)]
        ).repeat(2)[:m]
        x = torch.zeros((m, k), dtype=torch.float16)
        x[torch.arange(m), indices] = 1
        check(
            f"{projection} one-hot M={m}",
            gemm(x),
            reference[:, indices].t(),
            exact=True,
        )
    for m in (1, 9, 50, 51):
        x = torch.randn((m, k)).half()
        check(f"{projection} random M={m}", gemm(x), x.float() @ reference.t())


def test_moe(device):
    # Adjacent FP16 outputs share one 32-bit CAS word on sm_60. Alternating
    # signs and four split-K updates expose accidental numeric casts of FP16
    # bit patterns and lost updates to the neighboring half.
    k_atomic, n_atomic = 512, 128
    positive = torch.arange(n_atomic) % 2 == 0
    signed_codes = torch.where(positive, 0x99, 0x77).to(torch.uint8)
    packed_ones = signed_codes.view(1, n_atomic, 1).expand(1, n_atomic, k_atomic // 2)
    output = torch.empty((1, 1, n_atomic), dtype=torch.float16, device=device)
    zero_id = torch.zeros(1, dtype=torch.int32, device=device)
    torch.ops._moe_C.moe_wna16_gemm(
        torch.ones((1, k_atomic), dtype=torch.float16, device=device),
        output,
        packed_ones.contiguous().to(device),
        torch.ones((1, n_atomic, k_atomic // 128), dtype=torch.float16, device=device),
        None,
        None,
        zero_id,
        zero_id,
        zero_id + 1,
        1,
        1,
        128,
        128,
        4,
    )
    check(
        "native MoE FP16 atomic pair",
        output.flatten(),
        torch.where(positive, k_atomic, -k_atomic),
        exact=True,
    )

    # Three routed experts, two choices per token, four 128-value K splits.
    # The alignment is constructed on CPU to independently test address mapping.
    experts, n, k = 3, 128, 512
    top_ids = torch.tensor([[0, 1], [2, 0], [1, 2], [0, 2], [1, 0]])
    tokens, top_k = top_ids.shape
    codes = torch.randint(0, 16, (experts, n, k), dtype=torch.int32)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    packed = (codes.view(experts, n, k // 8, 8) << shifts).sum(
        dim=-1, dtype=torch.int32
    )
    scales = (torch.randint(1, 8, (experts, n, k // 128)).float() / 128).half()
    ref_w = (codes.float() - 8) * scales.float().repeat_interleave(128, dim=-1)
    q = packed.contiguous().view(torch.uint8).to(device)
    s = scales.to(device)
    tile = 4
    sorted_rows, block_experts = [], []
    for e in range(experts):
        rows = (top_ids.flatten() == e).nonzero().flatten().tolist()
        rows += [tokens * top_k] * (-len(rows) % tile)
        sorted_rows += rows
        block_experts += [e] * (len(rows) // tile)
    sorted_ids = torch.tensor(sorted_rows, dtype=torch.int32, device=device)
    post_pad = torch.tensor([len(sorted_rows)], dtype=torch.int32, device=device)
    router = torch.rand((tokens, top_k))
    for weighted, masked in ((False, False), (True, False), (True, True)):
        effective_top_k = 1 if weighted else top_k
        batch = tokens * top_k // effective_top_k
        a = torch.randn((batch, k)).half()
        expected = torch.zeros(tokens * top_k, n)
        for i, expert in enumerate(top_ids.flatten().tolist()):
            if not masked or expert != 2:
                expected[i] = a[i // effective_top_k].float() @ ref_w[expert].t()
        if weighted:
            expected *= router.reshape(-1, 1)
        expert_ids = torch.tensor(
            [-1 if masked and e == 2 else e for e in block_experts],
            dtype=torch.int32,
            device=device,
        )
        output = torch.empty((tokens, top_k, n), dtype=torch.float16, device=device)
        torch.ops._moe_C.moe_wna16_gemm(
            a.to(device),
            output,
            q,
            s,
            None,
            router.to(device) if weighted else None,
            sorted_ids,
            expert_ids,
            post_pad,
            effective_top_k,
            tile,
            128,
            128,
            4,
        )
        check(
            f"native MoE weighted={weighted} masked={masked}",
            output.flatten(0, 1),
            expected,
        )
        if masked:
            assert (
                output.flatten(0, 1)[(top_ids.flatten() == 2).to(device)]
                .count_nonzero()
                .item()
                == 0
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dense", "moe", "both"])
    parser.add_argument("--model", type=Path, help="HF compressed-tensors Qwen3.8 27B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--library",
        type=Path,
        action="append",
        required=True,
        help="built vLLM _C or _moe_C shared library (repeat for both)",
    )
    args = parser.parse_args()
    if args.mode in ("dense", "both") and args.model is None:
        parser.error("dense mode needs --model")
    torch.set_num_threads(2)
    torch.manual_seed(13)
    for library in args.library:
        torch.ops.load_library(str(library.resolve(strict=True)))
    print(
        torch.cuda.get_device_name(args.device),
        torch.__version__,
        torch.version.cuda,
        flush=True,
    )
    if args.mode in ("dense", "both"):
        for projection in ("gate_proj", "down_proj"):
            test_dense(args.model, args.device, projection)
    if args.mode in ("moe", "both"):
        test_moe(args.device)
