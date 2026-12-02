# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged FP16 attention for Pascal GPUs with 256- or 512-wide heads.

Without tensor cores Triton stages dot operands through shared memory. At
head size 512, a 16x512 FP32 query and a 512x16 FP32 key tile together
exceed the 48 KiB per-block limit. Prefill splits the head dimension in
half and reloads queries inside the loop. Decode and short MTP verification
use FP32 multiply-and-reduce over each group of query heads.

Adapted from qr0n/p100-vllm, commit 79788a036ac17edbd718bd272b12da11c1913ece.
"""

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_attention_helpers import (
    apply_softcap,
    cdiv_fn,
    compute_kv_seq_mask,
    compute_tile_loop_bounds,
    init_softmax_M,
    resolve_seq_and_query_len,
    softmax_step,
    store_segm_reduce_scalars,
)

TILE_SIZE = 16


@triton.jit
def kernel_splitd_attention(
    output_ptr,
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    sink_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    scale,
    softcap,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HALF: tl.constexpr,  # HEAD_SIZE_PADDED // 2
    USE_SOFTCAP: tl.constexpr,
    USE_SINKS: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    USE_CAUSAL: tl.constexpr,
    USE_MM_PREFIX: tl.constexpr,
    MAX_MM_RANGES: tl.constexpr,
    mm_prefix_range_ptr,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_k_cache_3: tl.constexpr,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    stride_v_cache_3: tl.constexpr,
    query_start_len_ptr,
    BLOCK_Q: tl.constexpr,
    num_seqs: tl.int32,
    BLOCK_M: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    IS_3D: tl.constexpr,
    segm_output_ptr=None,
    segm_max_ptr=None,
    segm_expsum_ptr=None,
    MM_PREFIX_CLAMP_SW: tl.constexpr = False,
):
    HEAD_SIZE_PADDED: tl.constexpr = 2 * HALF
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2) if IS_3D else 0

    (
        seq_idx,
        q_block_local_idx,
        cur_batch_in_all_start_index,
        cur_batch_query_len,
        seq_len,
    ) = resolve_seq_and_query_len(
        query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q
    )
    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return
    if IS_3D:
        tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE_SIZE)
        if segm_idx * tiles_per_segment * TILE_SIZE >= seq_len:
            return
    else:
        tiles_per_segment = 0

    offs_m = tl.arange(0, BLOCK_M)
    offs_h = tl.arange(0, HALF)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    q_row = query_offset_0[:, None] * query_stride_0 + query_offset_1[:, None] * (
        query_stride_1
    )
    mask_lo = offs_h < HEAD_SIZE
    mask_hi = (offs_h + HALF) < HEAD_SIZE
    # For GQA-6 a 32-lane tile holds five complete query tokens.
    # The two leftover lanes belong to the next tile and must not write it.
    query_mask_0 = (query_pos < cur_batch_query_len) & (
        offs_m < BLOCK_Q * num_queries_per_kv
    )
    query_mask_1 = query_offset_1 < num_query_heads
    q_mask = query_mask_0[:, None] & query_mask_1[:, None]

    block_table_offset = seq_idx * block_table_stride
    M = init_softmax_M(
        sink_ptr, query_offset_1, query_mask_1, segm_idx, BLOCK_M, USE_SINKS, IS_3D
    )
    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    acc_lo = tl.zeros([BLOCK_M, HALF], dtype=tl.float32)
    acc_hi = tl.zeros([BLOCK_M, HALF], dtype=tl.float32)
    context_len = seq_len - cur_batch_query_len
    dtype = query_ptr.dtype.element_ty

    loop_lo, loop_hi, max_seq_prefix_len = compute_tile_loop_bounds(
        context_len,
        seq_len,
        cur_batch_query_len,
        q_block_local_idx,
        segm_idx,
        tiles_per_segment,
        TILE_SIZE,
        BLOCK_M,
        BLOCK_Q,
        num_queries_per_kv,
        SLIDING_WINDOW,
        USE_MM_PREFIX,
        IS_3D,
        USE_CAUSAL,
        False,
        -1,
        -1,
        False,
        MM_PREFIX_CLAMP_SW,
        MAX_MM_RANGES,
        mm_prefix_range_ptr,
        seq_idx,
    )

    for j in range(loop_lo, loop_hi):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len
        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE,
            mask=tile_mask,
            other=0,
        ).to(tl.int64)
        k_base = (
            physical_block_idx[None, :] * stride_k_cache_0
            + kv_head_idx * stride_k_cache_2
            + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
        )
        v_base = (
            physical_block_idx[:, None] * stride_v_cache_0
            + kv_head_idx * stride_v_cache_2
            + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
        )
        # Loop-variant mask: keeps the Q loads (and their shared-memory
        # staging) inside the loop instead of hoisted and live throughout.
        qm = q_mask & (j >= loop_lo)

        q_lo = tl.load(
            query_ptr + q_row + offs_h[None, :], mask=qm & mask_lo[None, :], other=0.0
        )
        k_lo = tl.load(
            key_cache_ptr + k_base + offs_h[:, None] * stride_k_cache_3,
            mask=mask_lo[:, None] & tile_mask[None, :],
            other=0.0,
        ).to(dtype)
        S = tl.dot(q_lo, k_lo)
        q_hi = tl.load(
            query_ptr + q_row + (offs_h + HALF)[None, :],
            mask=qm & mask_hi[None, :],
            other=0.0,
        )
        k_hi = tl.load(
            key_cache_ptr + k_base + (offs_h + HALF)[:, None] * stride_k_cache_3,
            mask=mask_hi[:, None] & tile_mask[None, :],
            other=0.0,
        ).to(dtype)
        S = scale * (S + tl.dot(q_hi, k_hi))

        if USE_SOFTCAP:
            S = apply_softcap(S, softcap)
        seq_mask = compute_kv_seq_mask(
            context_len + query_pos[:, None],
            seq_offset,
            seq_idx,
            seq_len,
            mm_prefix_range_ptr,
            SLIDING_WINDOW,
            USE_MM_PREFIX,
            MAX_MM_RANGES,
            USE_CAUSAL,
            False,
            None,
            None,
            0,
            False,
            -1,
            -1,
            MM_PREFIX_CLAMP_SW,
        )
        S = tl.where(q_mask & seq_mask, S, float("-inf"))

        M, L, P, alpha = softmax_step(S, M, L)
        P = P.to(dtype)
        if SLIDING_WINDOW:
            # Rows of P that are fully masked still multiply V; zero V
            # outside the window like the generic kernel does.
            dist = context_len + q_block_local_idx * BLOCK_Q - seq_offset
            if USE_CAUSAL:
                v_ok = tile_mask & (dist < SLIDING_WINDOW)
            else:
                v_ok = tile_mask & (dist < SLIDING_WINDOW) & (dist > -SLIDING_WINDOW)
        else:
            v_ok = tile_mask

        v_lo = tl.load(
            value_cache_ptr + v_base + offs_h[None, :] * stride_v_cache_3,
            mask=mask_lo[None, :] & v_ok[:, None],
            other=0.0,
        ).to(dtype)
        acc_lo = acc_lo * alpha[:, None] + tl.dot(P, v_lo)
        v_hi = tl.load(
            value_cache_ptr + v_base + (offs_h + HALF)[None, :] * stride_v_cache_3,
            mask=mask_hi[None, :] & v_ok[:, None],
            other=0.0,
        ).to(dtype)
        acc_hi = acc_hi * alpha[:, None] + tl.dot(P, v_hi)

    if IS_3D:
        segm_row = (
            query_offset_0[:, None].to(tl.int64)
            * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
            + query_offset_1[:, None] * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
            + segm_idx * HEAD_SIZE_PADDED
        )
        tl.store(
            segm_output_ptr + segm_row + offs_h[None, :],
            acc_lo,
            mask=q_mask & mask_lo[None, :],
        )
        tl.store(
            segm_output_ptr + segm_row + (offs_h + HALF)[None, :],
            acc_hi,
            mask=q_mask & mask_hi[None, :],
        )
        store_segm_reduce_scalars(
            segm_max_ptr,
            segm_expsum_ptr,
            query_offset_0,
            query_offset_1,
            segm_idx,
            M,
            L,
            query_mask_0,
            query_mask_1,
            num_query_heads,
            NUM_SEGMENTS_PER_SEQ,
        )
    else:
        out_row = (
            query_offset_0[:, None] * output_stride_0
            + query_offset_1[:, None] * output_stride_1
        )
        tl.store(
            output_ptr + out_row + offs_h[None, :],
            acc_lo / L[:, None],
            mask=q_mask & mask_lo[None, :],
        )
        tl.store(
            output_ptr + out_row + (offs_h + HALF)[None, :],
            acc_hi / L[:, None],
            mask=q_mask & mask_hi[None, :],
        )


@triton.jit
def kernel_pascal_decode_attention(
    output_ptr,
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    scale,
    softcap,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    QP: tl.constexpr,  # query heads per program
    MAX_QUERY_LEN: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    output_stride_0: tl.int64,
    output_stride_1: tl.int64,
    BLOCK_SIZE: tl.constexpr,
    TILE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    SLIDING_WINDOW: tl.constexpr,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_k_cache_3: tl.constexpr,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    stride_v_cache_3: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    IS_3D: tl.constexpr,
    segm_output_ptr=None,
    segm_max_ptr=None,
    segm_expsum_ptr=None,
):
    """Compute one packed query token and KV head per segment, in FP32."""
    seq_idx = tl.program_id(0) // MAX_QUERY_LEN
    query_pos = tl.program_id(0) % MAX_QUERY_LEN
    groups_per_kv: tl.constexpr = (num_queries_per_kv + QP - 1) // QP
    kv_head_idx = tl.program_id(1) // groups_per_kv
    group = tl.program_id(1) % groups_per_kv
    segm_idx = tl.program_id(2) if IS_3D else 0
    start = tl.load(query_start_loc_ptr + seq_idx)
    end = tl.load(query_start_loc_ptr + seq_idx + 1)
    token_idx = start + query_pos
    if token_idx >= end:
        return
    seq_len = tl.load(seq_lens_ptr + seq_idx)
    if seq_len <= 0:
        return
    # The reducer uses the full sequence length to locate segment boundaries.
    # A verification query may only see its own position and earlier proposals.
    visible_len = seq_len if MAX_QUERY_LEN == 1 else seq_len - (end - token_idx - 1)

    if IS_3D:
        # Same segment split as reduce_segments (keyed on TILE).
        tiles_per_segment = cdiv_fn(seq_len, NUM_SEGMENTS_PER_SEQ * TILE)
        if segm_idx * tiles_per_segment * TILE >= seq_len:
            return
        tile_lo = segm_idx * tiles_per_segment
        tile_hi = tl.minimum(tile_lo + tiles_per_segment, cdiv_fn(seq_len, TILE))
    else:
        tile_lo = 0
        tile_hi = cdiv_fn(seq_len, TILE)
    tile_hi = tl.minimum(tile_hi, cdiv_fn(visible_len, TILE))
    if SLIDING_WINDOW > 0:
        first_key = tl.maximum(visible_len - SLIDING_WINDOW, 0)
        tile_lo = tl.maximum(tile_lo, first_key // TILE)
    else:
        first_key = 0

    offs_q = tl.arange(0, QP)
    offs_t = tl.arange(0, TILE)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    local_head = group * QP + offs_q
    head = kv_head_idx * num_queries_per_kv + local_head
    q_ok = local_head < num_queries_per_kv
    d_ok = offs_d < HEAD_SIZE
    q = tl.load(
        query_ptr
        + token_idx.to(tl.int64) * query_stride_0
        + head[:, None] * query_stride_1
        + offs_d[None, :],
        mask=q_ok[:, None] & d_ok[None, :],
        other=0.0,
    ).to(tl.float32)

    M = tl.full([QP], float("-inf"), dtype=tl.float32)
    L = tl.full([QP], 1.0, dtype=tl.float32)
    acc = tl.zeros([QP, HEAD_SIZE_PADDED], dtype=tl.float32)
    bt = block_tables_ptr + seq_idx * block_table_stride

    for j in range(tile_lo, tile_hi):
        pos = j * TILE + offs_t
        t_ok = (pos < visible_len) & (pos >= first_key)
        blk = tl.load(bt + pos // BLOCK_SIZE, mask=t_ok, other=0).to(tl.int64)
        slot = (pos % BLOCK_SIZE).to(tl.int64)
        kv_mask = t_ok[:, None] & d_ok[None, :]
        k = tl.load(
            key_cache_ptr
            + blk[:, None] * stride_k_cache_0
            + slot[:, None] * stride_k_cache_1
            + kv_head_idx * stride_k_cache_2
            + offs_d[None, :] * stride_k_cache_3,
            mask=kv_mask,
            other=0.0,
        ).to(tl.float32)
        # S : (QP, TILE)
        S = tl.sum(q[:, None, :] * k[None, :, :], axis=2) * scale
        if USE_SOFTCAP:
            S = apply_softcap(S, softcap)
        S = tl.where(q_ok[:, None] & t_ok[None, :], S, float("-inf"))
        M, L, P, alpha = softmax_step(S, M, L)
        v = tl.load(
            value_cache_ptr
            + blk[:, None] * stride_v_cache_0
            + slot[:, None] * stride_v_cache_1
            + kv_head_idx * stride_v_cache_2
            + offs_d[None, :] * stride_v_cache_3,
            mask=kv_mask,
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha[:, None] + tl.sum(P[:, :, None] * v[None, :, :], axis=1)

    if IS_3D:
        row = (
            token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
            + head * NUM_SEGMENTS_PER_SEQ
            + segm_idx
        )
        tl.store(
            segm_output_ptr + row[:, None] * HEAD_SIZE_PADDED + offs_d[None, :],
            acc,
            mask=q_ok[:, None] & d_ok[None, :],
        )
        tl.store(segm_max_ptr + row, M, mask=q_ok)
        tl.store(segm_expsum_ptr + row, L, mask=q_ok)
    else:
        tl.store(
            output_ptr
            + token_idx.to(tl.int64) * output_stride_0
            + head[:, None] * output_stride_1
            + offs_d[None, :],
            acc / L[:, None],
            mask=q_ok[:, None] & d_ok[None, :],
        )
