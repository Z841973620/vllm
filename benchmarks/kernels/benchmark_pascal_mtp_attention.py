# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA-event timings for paged Pascal MTP verification with one local KV head."""

import argparse
import itertools
import statistics

import torch

from vllm.v1.attention.ops.triton_unified_attention import unified_attention


def run(
    batch_size: int,
    kv_len: int,
    query_len: int,
    block: int,
    segments: int,
    repeats: int,
    workspace_rows: int | None,
    heads: int = 6,
) -> None:
    torch.manual_seed(42)
    dim = 256
    num_blocks = (kv_len + block - 1) // block
    table = torch.randperm(batch_size * num_blocks, device="cuda").int()
    table = table.view(batch_size, num_blocks)
    cache = torch.randn(
        batch_size * num_blocks, 1, block, 2 * dim, device="cuda", dtype=torch.float16
    )
    k, v = cache.transpose(1, 2).split(dim, dim=-1)
    q = torch.randn(
        batch_size * query_len, heads, dim, device="cuda", dtype=torch.float16
    )
    offsets = torch.arange(batch_size + 1, device="cuda", dtype=torch.int) * query_len
    lengths = torch.full((batch_size,), kv_len, device="cuda", dtype=torch.int)
    scratch = (workspace_rows or q.shape[0], heads, segments)
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=offsets,
        max_seqlen_q=query_len,
        seqused_k=lengths,
        max_seqlen_k=kv_len,
        softmax_scale=dim**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=table,
        softcap=0.0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
    )
    timings = {}
    outputs = {}
    for mode, workspace in (
        ("unsegmented", {}),
        (
            "dispatch",
            dict(
                seq_threshold_3D=scratch[0],
                num_par_softmax_segments=segments,
                softmax_segm_output=torch.empty((*scratch, dim), device="cuda"),
                softmax_segm_max=torch.empty(scratch, device="cuda"),
                softmax_segm_expsum=torch.empty(scratch, device="cuda"),
            ),
        ),
    ):
        out = torch.empty_like(q)
        for _ in range(3):
            unified_attention(out=out, **kwargs, **workspace)
        torch.accelerator.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            unified_attention(out=out, **kwargs, **workspace)
        stamps = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
        stamps[0].record()
        for idx in range(repeats):
            graph.replay()
            stamps[idx + 1].record()
        stamps[-1].synchronize()
        timings[mode] = statistics.median(
            begin.elapsed_time(end) for begin, end in zip(stamps, stamps[1:])
        )
        outputs[mode] = out

    max_error = 0.0
    positions = torch.arange(kv_len, device="cuda")
    for seq in range(batch_size):
        rows = table[seq].long()
        key = k[rows].view(-1, dim)[:kv_len].float()
        value = v[rows].view(-1, dim)[:kv_len].float()
        sl = slice(seq * query_len, (seq + 1) * query_len)
        scores = (q[sl].float() @ key.T) * dim**-0.5
        boundary = kv_len - query_len + torch.arange(query_len, device="cuda")
        scores.masked_fill_(positions[None, :] > boundary[:, None, None], float("-inf"))
        reference = scores.softmax(-1) @ value
        for out in outputs.values():
            torch.testing.assert_close(
                out[sl].float(), reference, atol=2e-3, rtol=0.012
            )
            max_error = max(max_error, (out[sl].float() - reference).abs().max().item())
    print(
        f"B={batch_size} H={heads}/1 D=256 Q={query_len} KV={kv_len} "
        f"page={block} workspace={scratch[0]}x{segments} "
        f"unsegmented={timings['unsegmented']:.3f}ms "
        f"dispatch={timings['dispatch']:.3f}ms "
        f"speedup={timings['unsegmented'] / timings['dispatch']:.2f}x "
        f"max_abs_error={max_error:.6g}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--lengths", nargs="+", type=int, default=[4096, 32768])
    parser.add_argument("--query-len", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--heads", type=int, choices=(4, 6), default=6)
    parser.add_argument(
        "--block-size",
        type=int,
        help="Defaults to 544 for four query heads, otherwise 800.",
    )
    parser.add_argument(
        "--segments", nargs="+", type=int, choices=(16, 32, 64), default=[16]
    )
    parser.add_argument(
        "--workspace-rows",
        type=int,
        help="Use the engine's allocated row count (64 with TP4/27B).",
    )
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if torch.cuda.get_device_capability() not in ((6, 0), (6, 1)):
        parser.error("requires an SM60 or SM61 GPU")
    if args.block_size is None:
        args.block_size = 544 if args.heads == 4 else 800
    for batch_size, kv_len, segments in itertools.product(
        args.batch_sizes, args.lengths, args.segments
    ):
        run(
            batch_size,
            kv_len,
            args.query_len,
            args.block_size,
            segments,
            args.repeats,
            args.workspace_rows,
            args.heads,
        )
