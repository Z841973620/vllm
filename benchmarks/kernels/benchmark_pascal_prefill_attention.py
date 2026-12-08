# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the Pascal tiled FP32 cuBLAS prefill operator with Pascal split-D.

The default cases reproduce the single-request chunks observed with Qwen3.8-27B
on four P100s. Select --batch-sizes 2 4 to exercise heterogeneous packed
batches. Each result measures one attention layer on one TP rank; batch size
counts sequences in that layer call, independently of HTTP concurrency.
Select --heads 4 for Qwen3.6 MoE TP4 (544-token pages) and its observed
single-request chunks. Mixed-sequence cases still use the dense model's
query/KV footprints as synthetic controls when --heads 4 is selected.
"""

import argparse
import json
import statistics
from collections.abc import Callable
from functools import partial
from itertools import accumulate

import torch

from vllm.v1.attention.ops.triton_unified_attention import _pascal_splitd_attention

HEADS, DIM, PAGE = 6, 256, 800
CHUNKS = {
    4096: ((3200, 3200), (896, 4096)),
    32768: ((8000, 8000), (8000, 16000), (8000, 24000), (7200, 31200), (1568, 32768)),
}

# Observed opt4 MoE prefill chunks with TP4, max_batch_tokens8192 and page544.
MOE_CHUNKS = {
    4096: ((3264, 3264), (832, 4096)),
    32768: ((8160, 8160), (8160, 16320), (8160, 24480), (7616, 32096), (672, 32768)),
}

# Each pair is (new query tokens, total valid KV tokens) for one request.
# Reconstruct the 32K pairs from the packed scheduler steps and cache boundaries.
MIXED_CHUNKS = {
    4096: {
        "synthetic-tail-cold": ((896, 4096), (3200, 3200)),
        "synthetic-four-sequence": ((1, 4001), (4, 3204), (895, 4095), (800, 800)),
    },
    32768: {
        "service-tail-cold": ((7200, 31200), (800, 800)),
        "service-final-next": ((1568, 32768), (6400, 7200)),
        "service-final-cold": ((1568, 32768), (6400, 6400)),
        "service-checkpoint-cold": ((800, 31200), (7200, 7200)),
        "service-final-warm": ((1568, 32768), (6400, 13600)),
        "synthetic-four-sequence": (
            (1, 32767),
            (4, 24004),
            (1568, 32768),
            (6400, 7200),
        ),
    },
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


def check_sequence(q, k, v, page_ids, kv_len, outputs, row_chunk):
    """Check one sequence in its own bottom-right causal coordinate system."""
    pages = page_ids[: (kv_len + PAGE - 1) // PAGE].long()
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
def run_case(
    context: int,
    case: str,
    sequences: tuple[tuple[int, int], ...],
    repeats: int,
    row_chunk: int,
):
    device = torch.device("cuda")
    query_lens = [q_len for q_len, _ in sequences]
    kv_lens = [kv_len for _, kv_len in sequences]
    batch_size = len(sequences)
    offsets = list(accumulate(query_lens, initial=0))
    pages_per_seq = [(length + PAGE - 1) // PAGE for length in kv_lens]
    n_pages = sum(pages_per_seq)
    page_ids = torch.randperm(n_pages, device=device, dtype=torch.int32)
    table = torch.full(
        (batch_size, max(pages_per_seq)), -1, device=device, dtype=torch.int32
    )
    for row, ids in enumerate(page_ids.split(pages_per_seq)):
        table[row, : ids.numel()] = ids
    cache = torch.randn(n_pages, PAGE, 1, 2 * DIM, dtype=torch.float16, device=device)
    k, v = cache.split(DIM, dim=-1)
    q = torch.randn(offsets[-1], HEADS, DIM, device=device, dtype=torch.float16)
    starts = torch.tensor(offsets, device=device, dtype=torch.int32)
    lengths = torch.tensor(kv_lens, device=device, dtype=torch.int32)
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
        max_seqlen_q=max(query_lens),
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
        total_num_q_blocks=offsets[-1] // (32 // HEADS) + batch_size,
        BLOCK_Q=32 // HEADS,
        BLOCK_M=32,
        num_seqs=batch_size,
        num_query_heads=HEADS,
        num_queries_per_kv=HEADS,
        head_size=DIM,
        head_size_padded=DIM,
        use_3d=False,
        num_par_softmax_segments=1,
        softmax_segm_output=None,
        softmax_segm_max=None,
        softmax_segm_expsum=None,
        use_pascal_native=True,
    )
    native_args = (outputs["native"], q, k, v, table, starts, lengths)
    if batch_size == 1:
        native = partial(
            torch.ops._C.pascal_prefill_attention, *native_args, kv_lens[0], DIM**-0.5
        )
    else:
        native = partial(
            torch.ops._C.pascal_prefill_attention_multi,
            *native_args,
            query_lens,
            kv_lens,
            DIM**-0.5,
        )
    results = {
        name: measure(fn, repeats)
        for name, fn in (("split_d", split_d), ("native", native))
    }
    errors = []
    for seq, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        errors.append(
            check_sequence(
                q[begin:end],
                k,
                v,
                table[seq],
                kv_lens[seq],
                {name: out[begin:end] for name, out in outputs.items()},
                row_chunk,
            )
        )
    for name, metrics in results.items():
        print(
            json.dumps(
                {
                    "prompt_tokens": context,
                    "case": case,
                    "batch_size": batch_size,
                    "query_heads": HEADS,
                    "page_size": PAGE,
                    "query_tokens": offsets[-1],
                    "kv_tokens": max(kv_lens),
                    "query_lens": query_lens,
                    "kv_lens": kv_lens,
                    "implementation": name,
                    "repeats": repeats,
                    **metrics,
                    # Report the worst sequence so a short row cannot be hidden.
                    "max_abs_error": max(err[name]["max_abs_error"] for err in errors),
                    "relative_l2_error": max(
                        err[name]["relative_l2_error"] for err in errors
                    ),
                    "errors_by_sequence": [err[name] for err in errors],
                }
            ),
            flush=True,
        )


def main():
    global HEADS, PAGE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--contexts", type=int, choices=tuple(CHUNKS), nargs="+", default=list(CHUNKS)
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        choices=(1, 2, 4),
        nargs="+",
        default=[1],
        help="Sequences packed in one layer call (default: single-sequence controls).",
    )
    parser.add_argument(
        "--heads",
        type=int,
        choices=(4, 6),
        default=6,
        help="TP4 query heads; selects page544 for 4 or page800 for 6.",
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--reference-query-chunk", type=int, default=32)
    args = parser.parse_args()
    HEADS, PAGE = args.heads, 544 if args.heads == 4 else 800
    if min(args.repeats, args.reference_query_chunk) < 1:
        parser.error("repeat count and reference query chunk must be positive")
    from vllm import _custom_ops  # noqa: F401 - load the CUDA operator
    from vllm.platforms import current_platform

    if (
        not current_platform.is_cuda()
        or current_platform.get_device_capability() not in ((6, 0), (6, 1))
    ):
        parser.error("requires an SM60 or SM61 GPU")
    if not hasattr(torch.ops._C, "pascal_prefill_attention"):
        parser.error("requires a vLLM build with the Pascal prefill operator")
    if any(size > 1 for size in args.batch_sizes) and not hasattr(
        torch.ops._C, "pascal_prefill_attention_multi"
    ):
        parser.error("multi-sequence cases require the Pascal multi-sequence operator")
    torch.manual_seed(192)
    torch.set_float32_matmul_precision("highest")
    single_chunks = MOE_CHUNKS if args.heads == 4 else CHUNKS
    for context in args.contexts:
        if 1 in args.batch_sizes:
            for q_len, kv_len in single_chunks[context]:
                run_case(
                    context,
                    "single",
                    ((q_len, kv_len),),
                    args.repeats,
                    args.reference_query_chunk,
                )
        for label, sequences in MIXED_CHUNKS[context].items():
            if args.heads == 4:
                label = "synthetic-dense-footprint-" + label
            if len(sequences) in args.batch_sizes:
                run_case(
                    context, label, sequences, args.repeats, args.reference_query_chunk
                )


if __name__ == "__main__":
    main()
