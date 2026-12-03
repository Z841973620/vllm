# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the GP100 tiled FP32 cuBLAS prefill operator with Pascal split-D.

The default cases reproduce the single-request chunks observed with Qwen3.8-27B
on four P100s. Each result is for a single attention layer on one TP rank.
"""

import argparse
import json
import statistics
from collections.abc import Callable
from functools import partial

import torch

from vllm.v1.attention.ops.triton_unified_attention import _pascal_splitd_attention

HEADS, DIM, PAGE = 6, 256, 800
CHUNKS = {
    4096: ((3200, 3200), (896, 4096)),
    32768: ((8000, 8000), (8000, 16000), (8000, 24000), (7200, 31200), (1568, 32768)),
}


def measure(run: Callable[[], None], repeats: int) -> dict[str, float]:
    for _ in range(2):
        run()
    torch.accelerator.synchronize()
    memory = torch.accelerator.memory
    memory.reset_peak_memory_stats()
    allocated = memory.memory_allocated()
    run()
    torch.accelerator.synchronize()
    scratch = (memory.max_memory_allocated() - allocated) / 2**20

    def median_ms(fn: Callable[[], None]) -> float:
        stamps = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
        stamps[0].record()
        for stamp in stamps[1:]:
            fn()
            stamp.record()
        stamps[-1].synchronize()
        return statistics.median(a.elapsed_time(b) for a, b in zip(stamps, stamps[1:]))

    eager_ms = median_ms(run)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    graph_ms = median_ms(graph.replay)
    return {
        "eager_cuda_event_ms": eager_ms,
        "graph_replay_ms": graph_ms,
        "additional_peak_allocated_mib": scratch,
    }


def check_outputs(q, k, v, table, kv_len, outputs, row_chunk):
    """Check every query against an independent, query-chunked FP32 softmax."""
    pages = table[0].long()
    keys = k[pages].reshape(-1, DIM)[:kv_len].float()
    values = v[pages].reshape(-1, DIM)[:kv_len].float()
    key_pos = torch.arange(kv_len, device=q.device)
    query_len = q.shape[0]
    norm2 = q.new_zeros((), dtype=torch.float64)
    max_abs = {name: torch.zeros_like(norm2) for name in outputs}
    err2 = {name: torch.zeros_like(norm2) for name in outputs}
    for start in range(0, query_len, row_chunk):
        stop = min(start + row_chunk, query_len)
        rows = stop - start
        last = kv_len - query_len + torch.arange(start, stop, device=q.device)
        scores = q[start:stop].reshape(-1, DIM).float() @ keys.T
        scores = scores.view(rows, HEADS, kv_len).mul_(DIM**-0.5)
        scores.masked_fill_(key_pos[None, None, :] > last[:, None, None], -torch.inf)
        prob = scores.softmax(-1).reshape(-1, kv_len)
        reference = (prob @ values).view(rows, HEADS, DIM)
        norm2 += reference.square().sum(dtype=torch.float64)
        for name, out in outputs.items():
            actual = out[start:stop].float()
            torch.testing.assert_close(actual, reference, rtol=0.012, atol=0.002)
            error = actual - reference
            max_abs[name] = torch.maximum(max_abs[name], error.abs().max())
            err2[name] += error.square().sum(dtype=torch.float64)
    return {
        name: {
            "max_abs_error": max_abs[name].item(),
            "relative_l2_error": (err2[name] / norm2.clamp_min(1e-30)).sqrt().item(),
        }
        for name in outputs
    }


@torch.inference_mode()
def run_case(context: int, q_len: int, kv_len: int, repeats: int, row_chunk: int):
    device = torch.device("cuda")
    n_pages = (kv_len + PAGE - 1) // PAGE
    table = torch.randperm(n_pages, device=device, dtype=torch.int32).view(1, -1)
    cache = torch.randn(n_pages, PAGE, 1, 2 * DIM, dtype=torch.float16, device=device)
    k, v = cache.split(DIM, dim=-1)
    q = torch.randn(q_len, HEADS, DIM, device=device, dtype=torch.float16)
    starts = torch.tensor([0, q_len], device=device, dtype=torch.int32)
    lengths = torch.tensor([kv_len], device=device, dtype=torch.int32)
    outputs = {name: torch.full_like(q, torch.nan) for name in ("split_d", "native")}
    # Call the prior implementation directly so enabling the new public op
    # cannot silently turn the baseline into another native run.
    split_d = partial(
        _pascal_splitd_attention,
        q=q,
        k=k,
        v=v,
        out=outputs["split_d"],
        cu_seqlens_q=starts,
        max_seqlen_q=q_len,
        seqused_k=lengths,
        block_table=table,
        softcap=0.0,
        sinks=None,
        softmax_scale=DIM**-0.5,
        window_size=(-1, -1),
        use_causal=True,
        mm_prefix_range=None,
        use_mm_prefix=False,
        max_mm_ranges=0,
        mm_prefix_clamp_sliding_window=False,
        total_num_q_blocks=q_len // 5 + 1,
        BLOCK_Q=5,
        BLOCK_M=32,
        num_seqs=1,
        num_query_heads=HEADS,
        num_queries_per_kv=HEADS,
        head_size=DIM,
        head_size_padded=DIM,
        use_3d=False,
        num_par_softmax_segments=1,
        softmax_segm_output=None,
        softmax_segm_max=None,
        softmax_segm_expsum=None,
        is_sm60=True,
    )
    native = partial(
        torch.ops._C.pascal_prefill_attention,
        outputs["native"],
        q,
        k,
        v,
        table,
        starts,
        lengths,
        kv_len,
        DIM**-0.5,
    )
    results = {
        name: measure(fn, repeats)
        for name, fn in (("split_d", split_d), ("native", native))
    }
    errors = check_outputs(q, k, v, table, kv_len, outputs, row_chunk)
    for name, metrics in results.items():
        print(
            json.dumps(
                {
                    "prompt_tokens": context,
                    "query_tokens": q_len,
                    "kv_tokens": kv_len,
                    "implementation": name,
                    "repeats": repeats,
                    **metrics,
                    **errors[name],
                }
            ),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contexts", type=int, choices=tuple(CHUNKS), nargs="+", default=list(CHUNKS)
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--reference-query-chunk", type=int, default=32)
    args = parser.parse_args()
    if min(args.repeats, args.reference_query_chunk) < 1:
        parser.error("repeat count and reference query chunk must be positive")
    from vllm import _custom_ops  # noqa: F401 - load the CUDA operator
    from vllm.platforms import current_platform

    if not current_platform.is_cuda() or not current_platform.is_device_capability(60):
        parser.error("requires an SM60 GPU")
    if not hasattr(torch.ops._C, "pascal_prefill_attention"):
        parser.error("requires a vLLM build with the Pascal prefill operator")
    torch.manual_seed(192)
    torch.set_float32_matmul_precision("highest")
    for context in args.contexts:
        for q_len, kv_len in CHUNKS[context]:
            run_case(context, q_len, kv_len, args.repeats, args.reference_query_chunk)


if __name__ == "__main__":
    main()
