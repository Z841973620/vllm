# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from itertools import accumulate
from unittest.mock import patch

import pytest
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.ops.triton_attention_helpers import (
    apply_softcap,
    compute_tile_loop_bounds,
)
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from vllm.v1.kv_cache_interface import KVQuantMode

pytestmark = pytest.mark.skip_global_cleanup

DEVICE_TYPE = current_platform.device_type

NUM_HEADS = [(4, 4), (8, 2), (5, 1)]
HEAD_SIZES = [128, 256]
BLOCK_SIZES = [16]

DTYPES = [torch.bfloat16]
QDTYPES = [None, current_platform.fp8_dtype()]
FP8_DTYPE = current_platform.fp8_dtype()

# one value large enough to test overflow in index calculation.
# one value small enough to test the schema op check
NUM_BLOCKS = [32768, 2048]

# 0: use 2D kernel for decode
# 8: use 3D kernel for decode
SEQ_THRESHOLD_3D_VALUES = [0, 8]


@triton.jit
def _compute_clamped_mm_tile_bounds(
    output_ptr,
    mm_prefix_range_ptr,
    USE_CAUSAL: tl.constexpr,
    USE_PER_SEQ_CAUSAL: tl.constexpr,
    CHUNK_LOOKBACK: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
):
    loop_lo, loop_hi, max_seq_prefix_len = compute_tile_loop_bounds(
        0,  # context_len
        4096,  # seq_len
        4096,  # cur_batch_query_len
        140,  # q_block_local_idx: query positions [1120, 1127]
        0,  # segm_idx_or_0
        0,  # tiles_per_segment_or_0
        32,  # TILE_SIZE
        16,  # BLOCK_M
        8,  # BLOCK_Q
        2,  # num_queries_per_kv
        1024,  # SLIDING_WINDOW
        True,  # USE_MM_PREFIX
        False,  # IS_3D
        USE_CAUSAL,
        USE_PER_SEQ_CAUSAL,
        CHUNK_LOOKBACK,
        CHUNK_SIZE,
        False,  # USE_R_SWA
        True,  # MM_PREFIX_CLAMP_SW
        2,  # MAX_MM_RANGES
        mm_prefix_range_ptr,
        0,  # seq_idx
    )
    tl.store(output_ptr, loop_lo)
    tl.store(output_ptr + 1, loop_hi)
    tl.store(output_ptr + 2, max_seq_prefix_len)


def test_clamped_mm_prefix_prunes_sliding_window_tiles() -> None:
    """Retain an intersecting image range without scanning the full sequence."""
    mm_prefix_ranges = torch.tensor(
        [[[1024, 2303], [0, 0]]], dtype=torch.int32, device=DEVICE_TYPE
    )
    bounds = torch.empty(3, dtype=torch.int32, device=DEVICE_TYPE)

    _compute_clamped_mm_tile_bounds[(1,)](
        bounds,
        mm_prefix_ranges,
        USE_CAUSAL=True,
        USE_PER_SEQ_CAUSAL=False,
        CHUNK_LOOKBACK=-1,
        CHUNK_SIZE=-1,
    )

    # The range is wider than the sliding window, so the upper bound must use
    # its inclusive endpoint rather than query_pos + sliding_window.
    assert bounds.tolist() == [3, 72, 4096]


@pytest.mark.parametrize(
    ("use_causal", "use_per_seq_causal"), [(False, False), (True, True)]
)
def test_clamped_mm_prefix_preserves_noncausal_right_window(
    use_causal: bool, use_per_seq_causal: bool
) -> None:
    """Union the non-causal right window with intersecting image ranges."""
    mm_prefix_ranges = torch.tensor(
        [[[1024, 1500], [0, 0]]], dtype=torch.int32, device=DEVICE_TYPE
    )
    bounds = torch.empty(3, dtype=torch.int32, device=DEVICE_TYPE)

    _compute_clamped_mm_tile_bounds[(1,)](
        bounds,
        mm_prefix_ranges,
        USE_CAUSAL=use_causal,
        USE_PER_SEQ_CAUSAL=use_per_seq_causal,
        CHUNK_LOOKBACK=-1,
        CHUNK_SIZE=-1,
    )

    # q_hi=1127 and window=1024 admit keys through 2150, beyond the image
    # range endpoint at 1500. Tile 67 must therefore remain in the loop.
    assert bounds.tolist() == [3, 68, 4096]


def ref_paged_attn(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_lens: list[int],
    kv_lens: list[int],
    block_tables: torch.Tensor,
    scale: float,
    sliding_window: int | None = None,
    soft_cap: float | None = None,
) -> torch.Tensor:
    num_seqs = len(query_lens)
    block_tables = block_tables.cpu().numpy()
    _, block_size, num_kv_heads, head_size = key_cache.shape
    head_size_v = value_cache.shape[-1]

    outputs: list[torch.Tensor] = []
    start_idx = 0
    for i in range(num_seqs):
        query_len = query_lens[i]
        kv_len = kv_lens[i]
        q = query[start_idx : start_idx + query_len]
        q *= scale

        num_kv_blocks = (kv_len + block_size - 1) // block_size
        block_indices = block_tables[i, :num_kv_blocks]

        k = key_cache[block_indices].view(-1, num_kv_heads, head_size)
        k = k[:kv_len]
        v = value_cache[block_indices].view(-1, num_kv_heads, head_size_v)
        v = v[:kv_len]

        if q.shape[1] != k.shape[1]:
            k = torch.repeat_interleave(k, q.shape[1] // k.shape[1], dim=1)
            v = torch.repeat_interleave(v, q.shape[1] // v.shape[1], dim=1)
        attn = torch.einsum("qhd,khd->hqk", q, k).float()
        empty_mask = torch.ones(query_len, kv_len)
        mask = torch.triu(empty_mask, diagonal=kv_len - query_len + 1).bool()
        if sliding_window is not None:
            sliding_window_mask = (
                torch.triu(
                    empty_mask, diagonal=kv_len - (query_len + sliding_window) + 1
                )
                .bool()
                .logical_not()
            )
            mask |= sliding_window_mask
        if soft_cap is not None and soft_cap > 0:
            attn = soft_cap * torch.tanh(attn / soft_cap)
        attn.masked_fill_(mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1).to(v.dtype)
        out = torch.einsum("hqk,khd->qhd", attn, v)

        outputs.append(out)
        start_idx += query_len

    return torch.cat(outputs, dim=0)


@torch.inference_mode()
def test_fp8_softmax_preserves_small_probabilities() -> None:
    """Keep exp(-8) contributions that underflow when cast directly to E4M3."""
    device = torch.device(DEVICE_TYPE)
    num_tokens = block_size = 32
    head_size = 128

    query = torch.zeros(1, 1, head_size, dtype=FP8_DTYPE, device=device)
    query[..., 0] = 1
    key_cache = torch.zeros(1, block_size, 1, head_size, dtype=FP8_DTYPE, device=device)
    key_cache[:, 1:, :, 0] = -8
    value_cache = torch.ones_like(key_cache)
    value_cache[:, 0] = 0
    output = torch.empty(1, 1, head_size, dtype=torch.bfloat16, device=device)

    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device=device)
    seqused_k = torch.tensor([num_tokens], dtype=torch.int32, device=device)
    block_table = torch.tensor([[0]], dtype=torch.int32, device=device)
    scale = torch.ones(1, dtype=torch.float32, device=device)

    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=1,
        seqused_k=seqused_k,
        max_seqlen_k=num_tokens,
        softmax_scale=1.0,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        softcap=0,
        q_descale=scale,
        k_descale=scale,
        v_descale=scale,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )

    scores = torch.einsum("qhd,thd->qht", query.float(), key_cache[0].float())
    probabilities = torch.softmax(scores, dim=-1)
    expected = torch.einsum("qht,thd->qhd", probabilities, value_cache[0].float())

    torch.testing.assert_close(output.float(), expected, atol=5e-5, rtol=1e-2)


def ref_paged_clamped_mm_attn(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    query_lens: list[int],
    kv_lens: list[int],
    block_tables: torch.Tensor,
    mm_ranges: list[list[tuple[int, int]]],
    scale: float,
    sliding_window: int,
    chunk_lookback: int,
) -> torch.Tensor:
    block_tables_cpu = block_tables.cpu().numpy()
    _, block_size, num_kv_heads, head_size = key_cache.shape
    chunk_size = sliding_window // (chunk_lookback + 1)

    outputs: list[torch.Tensor] = []
    query_start = 0
    for req_idx, (query_len, kv_len) in enumerate(zip(query_lens, kv_lens)):
        query_i = query[query_start : query_start + query_len].float()
        context_len = kv_len - query_len
        query_pos = torch.arange(query_len, device=query.device) + context_len
        key_pos = torch.arange(kv_len, device=query.device)

        num_kv_blocks = (kv_len + block_size - 1) // block_size
        block_indices = block_tables_cpu[req_idx, :num_kv_blocks]
        key_i = key_cache[block_indices].view(-1, num_kv_heads, head_size)[:kv_len]
        value_i = value_cache[block_indices].view(-1, num_kv_heads, head_size)[:kv_len]
        if query_i.shape[1] != key_i.shape[1]:
            repeats = query_i.shape[1] // key_i.shape[1]
            key_i = torch.repeat_interleave(key_i, repeats, dim=1)
            value_i = torch.repeat_interleave(value_i, repeats, dim=1)

        delta = query_pos[:, None] - key_pos[None, :]
        keep = (delta >= 0) & (
            query_pos[:, None] // chunk_size - key_pos[None, :] // chunk_size
            <= chunk_lookback
        )
        for range_start, range_end in mm_ranges[req_idx]:
            q_in_range = (query_pos >= range_start) & (query_pos <= range_end)
            k_in_range = (key_pos >= range_start) & (key_pos <= range_end)
            mm_mask = q_in_range[:, None] & k_in_range[None, :]
            keep |= mm_mask & (delta < sliding_window)

        scores = torch.einsum("qhd,khd->hqk", query_i, key_i.float()) * scale
        scores.masked_fill_(~keep[None], float("-inf"))
        probs = scores.softmax(-1).to(value_i.dtype)
        outputs.append(torch.einsum("hqk,khd->qhd", probs, value_i))
        query_start += query_len

    return torch.cat(outputs)


@torch.inference_mode()
def test_triton_unified_attn_clamped_mm_matches_dense_reference() -> None:
    set_random_seed(0)
    query_lens = [384, 96]
    kv_lens_list = [384, 320]
    mm_ranges = [[(32, 351)], [(160, 287)]]
    sliding_window = 128
    chunk_lookback = 0
    block_size = 16
    num_query_heads = 4
    num_kv_heads = 2
    head_size = 128
    scale = head_size**-0.5

    query = torch.randn(
        sum(query_lens),
        num_query_heads,
        head_size,
        dtype=torch.bfloat16,
        device=DEVICE_TYPE,
    )
    num_blocks_per_req = [
        (kv_len + block_size - 1) // block_size for kv_len in kv_lens_list
    ]
    total_blocks = sum(num_blocks_per_req)
    key_cache = torch.randn(
        total_blocks,
        block_size,
        num_kv_heads,
        head_size,
        dtype=torch.bfloat16,
        device=DEVICE_TYPE,
    )
    value_cache = torch.randn_like(key_cache)

    block_tables = torch.zeros(
        len(query_lens),
        max(num_blocks_per_req),
        dtype=torch.int32,
        device=DEVICE_TYPE,
    )
    block_start = 0
    for req_idx, num_blocks in enumerate(num_blocks_per_req):
        block_tables[req_idx, :num_blocks] = torch.arange(
            block_start,
            block_start + num_blocks,
            dtype=torch.int32,
            device=DEVICE_TYPE,
        )
        block_start += num_blocks

    cu_seqlens_q = torch.tensor(
        [0] + query_lens, dtype=torch.int32, device=DEVICE_TYPE
    ).cumsum(0, dtype=torch.int32)
    kv_lens = torch.tensor(kv_lens_list, dtype=torch.int32, device=DEVICE_TYPE)
    mm_prefix_range = torch.tensor(
        [[[32, 351]], [[160, 287]]], dtype=torch.int32, device=DEVICE_TYPE
    )
    actual = torch.empty_like(query)

    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=actual,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max(query_lens),
        seqused_k=kv_lens,
        max_seqlen_k=max(kv_lens_list),
        softmax_scale=scale,
        causal=True,
        window_size=(sliding_window - 1, 0),
        block_table=block_tables,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        mm_prefix_range=mm_prefix_range,
        chunk_lookback=chunk_lookback,
        mm_prefix_clamp_sliding_window=True,
    )

    expected = ref_paged_clamped_mm_attn(
        query,
        key_cache,
        value_cache,
        query_lens,
        kv_lens_list,
        block_tables,
        mm_ranges,
        scale,
        sliding_window,
        chunk_lookback,
    )
    chunk_only = ref_paged_clamped_mm_attn(
        query,
        key_cache,
        value_cache,
        query_lens,
        kv_lens_list,
        block_tables,
        [[], []],
        scale,
        sliding_window,
        chunk_lookback,
    )

    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)
    assert not torch.allclose(expected, chunk_only, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "seq_lens", [[(1, 1328), (5, 18), (129, 463)], [(1, 523), (1, 37), (1, 2011)]]
)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("sliding_window", [None, 64, 128, 256])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("soft_cap", [None, 50.0])
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("q_dtype", QDTYPES)
@pytest.mark.parametrize("seq_threshold_3D", SEQ_THRESHOLD_3D_VALUES)
@torch.inference_mode()
def test_triton_unified_attn(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    sliding_window: int | None,
    dtype: torch.dtype,
    block_size: int,
    soft_cap: float | None,
    num_blocks: int,
    q_dtype: torch.dtype | None,
    seq_threshold_3D: int,
) -> None:
    torch.set_default_device(DEVICE_TYPE)

    set_random_seed(0)
    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    window_size = (sliding_window - 1, 0) if sliding_window is not None else (-1, -1)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
    )
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )
    kv_lens = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (num_seqs, max_num_blocks_per_seq), dtype=torch.int32
    )

    output = torch.empty_like(query)

    maybe_quantized_query = query
    maybe_quantized_key_cache = key_cache
    maybe_quantized_value_cache = value_cache
    q_descale = None
    k_descale = None
    v_descale = None
    kv_quant_mode = KVQuantMode.NONE
    if q_dtype is not None:
        # Use non-1 scales so FP8 Q/K/V descale handling is tested explicitly.
        q_scale = torch.tensor(0.75, dtype=torch.float32)
        k_scale = torch.tensor(0.5, dtype=torch.float32)
        v_scale = torch.tensor(0.25, dtype=torch.float32)
        q_descale = q_scale
        scale_shape = (num_seqs, num_kv_heads)
        k_descale = torch.full(scale_shape, k_scale.item(), dtype=torch.float32)
        v_descale = torch.full(scale_shape, v_scale.item(), dtype=torch.float32)
        maybe_quantized_query = (query / q_scale).to(q_dtype)
        maybe_quantized_key_cache = (key_cache / k_scale).to(q_dtype)
        maybe_quantized_value_cache = (value_cache / v_scale).to(q_dtype)
        kv_quant_mode = KVQuantMode.FP8_PER_TENSOR

    num_par_softmax_segments = 16
    head_size_padded = next_power_of_2(head_size)
    softmax_segm_output = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments, head_size_padded),
        dtype=torch.float32,
    )
    softmax_segm_max = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )
    softmax_segm_expsum = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )

    unified_attention(
        q=maybe_quantized_query,
        k=maybe_quantized_key_cache,
        v=maybe_quantized_value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=soft_cap if soft_cap is not None else 0,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        seq_threshold_3D=seq_threshold_3D,
        num_par_softmax_segments=num_par_softmax_segments,
        softmax_segm_output=softmax_segm_output,
        softmax_segm_max=softmax_segm_max,
        softmax_segm_expsum=softmax_segm_expsum,
        kv_quant_mode=kv_quant_mode,
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
    )
    atol, rtol = 1.5e-2, 1e-2
    if q_dtype is not None:
        atol, rtol = 1.5e-1, 1.5e-1
    (
        torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol),
        f"{torch.max(torch.abs(output - ref_output))}",
    )


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or current_platform.get_device_capability() not in ((6, 0), (6, 1)),
    reason="requires the Pascal split-D attention backend",
)
@pytest.mark.parametrize("num_heads", [(12, 2), (8, 1), (4, 1), (6, 1)])
@pytest.mark.parametrize(
    "seq_lens,seq_threshold_3D",
    [
        ([(1, 31), (0, 17), (1, 47)], 8),  # compact token offsets, segmented decode
        ([(1, 48), (0, 17), (1, 39)], 0),  # same layout without segment reduction
        ([(17, 47), (1, 31), (13, 43)], 8),  # GQA-6 crosses partial query tiles
    ],
)
def test_pascal_paged_fp16_attention(
    num_heads: tuple[int, int],
    seq_lens: list[tuple[int, int]],
    seq_threshold_3D: int,
) -> None:
    test_triton_unified_attn(
        seq_lens=seq_lens,
        num_heads=num_heads,
        head_size=256,
        sliding_window=None,
        dtype=torch.float16,
        block_size=16,
        soft_cap=None,
        num_blocks=32,
        q_dtype=None,
        seq_threshold_3D=seq_threshold_3D,
    )


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or current_platform.get_device_capability() not in ((6, 0), (6, 1)),
    reason="requires the SM60/61 MTP attention backend",
)
@pytest.mark.parametrize(
    "head_size,seq_lens,workspace_rows,window",
    [
        (256, [(4, 33), (0, 0), (2, 17), (3, 65), (1, 16)], 16, None),
        (512, [(2, 9), (0, 0), (1, 19)], 4, 5),
        (256, [(3, 17), (2, 33), (0, 0), (1, 63)], 8, 7),
        (256, [(4, 33), (0, 0), (3, 65)], 3, None),  # insufficient scratch
    ],
)
def test_pascal_causal_mtp_segments(
    head_size: int,
    seq_lens: list[tuple[int, int]],
    workspace_rows: int,
    window: int | None,
) -> None:
    """Ragged proposals mask future tokens across segment and page boundaries."""
    test_triton_unified_attn(
        seq_lens=seq_lens,
        num_heads=(12, 2),
        head_size=head_size,
        sliding_window=window,
        dtype=torch.float16,
        block_size=16,
        soft_cap=4.0,
        num_blocks=32,
        q_dtype=None,
        seq_threshold_3D=workspace_rows,
    )


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or current_platform.get_device_capability() not in ((6, 0), (6, 1)),
    reason="requires the SM60/61 MTP attention backend",
)
@pytest.mark.parametrize("heads,page", [(6, 800), (4, 544)])
def test_pascal_mtp_padded_graph_replay(heads: int, page: int) -> None:
    """Replay packed requests across non-power-of-two cache pages."""
    device = torch.device(DEVICE_TYPE)
    set_random_seed(42)
    dim, block, segments = 256, page, 16
    q = torch.randn(8, heads, dim, device=device, dtype=torch.float16)
    cache = torch.randn(12, 1, block, 2 * dim, device=device, dtype=torch.float16)
    k, v = cache.transpose(1, 2).split(dim, dim=-1)
    table = torch.randperm(12, device=device).int().view(4, 3)
    out = torch.full_like(q, 17)
    offsets = torch.tensor([0, 4, 4, 6, 6], device=device, dtype=torch.int32)
    lengths = torch.ones(4, device=device, dtype=torch.int32)
    scratch_shape = (8, heads, segments)
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=offsets,
        max_seqlen_q=4,
        seqused_k=lengths,
        max_seqlen_k=2 * page + 1,
        softmax_scale=dim**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=table,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        seq_threshold_3D=8,
        num_par_softmax_segments=segments,
        softmax_segm_output=torch.empty((*scratch_shape, dim), device=device),
        softmax_segm_max=torch.empty(scratch_shape, device=device),
        softmax_segm_expsum=torch.empty(scratch_shape, device=device),
    )
    unified_attention(**kwargs)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        unified_attention(**kwargs)

    # Full-graph capture sets every KV length to one, even when four
    # proposal queries share it. Only the final query can see the first key.
    graph.replay()
    assert torch.count_nonzero(out[[0, 1, 2, 4]]).item() == 0
    assert (out[6:] == 17).all().item()

    query_lens, kv_lens = [2, 0, 3, 0], [2 * page + 1, 0, page + 2, 0]
    offsets.copy_(torch.tensor([0, 2, 2, 5, 5], device=device))
    lengths.copy_(torch.tensor(kv_lens, device=device))
    out.fill_(17)
    graph.replay()
    # ref_paged_attn constructs its masks on the default device.
    with torch.device(device):
        reference = ref_paged_attn(
            q[:5].float(),
            k.float(),
            v.float(),
            query_lens,
            kv_lens,
            table,
            dim**-0.5,
        )
    torch.testing.assert_close(out[:5].float(), reference, atol=2e-4, rtol=0.01)
    assert (out[5:] == 17).all().item()


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or current_platform.get_device_capability() not in ((6, 0), (6, 1)),
    reason="requires SM60/61 single-request paged attention",
)
@pytest.mark.parametrize("query_cap,offset", [(1, 0), (4, 0), (4, 1), (1025, 1)])
@pytest.mark.parametrize("heads,page", [(6, 800), (4, 544)])
def test_pascal_single_request_graph_ignores_padded_kv(
    query_cap: int, offset: int, heads: int, page: int
) -> None:
    """Replay ragged query counts and page tails with aligned and unaligned vectors."""
    with torch.device("cuda"):
        set_random_seed(192)
        dim = 256
        q = torch.randn(query_cap + 1, heads, dim + offset, dtype=torch.float16)[
            ..., offset:
        ]
        out = torch.full_like(q, 17)
        cache = torch.randn(3, page, 1, 2 * dim + offset, dtype=torch.float16)
        k, v = cache[..., offset:].split(dim, dim=-1)
        table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
        lengths = torch.ones(1, dtype=torch.int32)
        starts = torch.tensor([0, query_cap], dtype=torch.int32)
        scratch = (64, heads, 16)
        kwargs = dict(
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=starts,
            max_seqlen_q=query_cap,
            seqused_k=lengths,
            max_seqlen_k=2 * page + 1,
            softmax_scale=dim**-0.5,
            causal=True,
            window_size=(-1, -1),
            block_table=table,
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            seq_threshold_3D=64,
            num_par_softmax_segments=16,
            softmax_segm_output=torch.empty((*scratch, dim)),
            softmax_segm_max=torch.empty(scratch),
            softmax_segm_expsum=torch.empty(scratch),
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            if query_cap > 4:
                op = torch.ops._C.pascal_prefill_attention
                with patch.object(
                    torch.ops._C, "pascal_prefill_attention", wraps=op
                ) as traced:
                    unified_attention(**kwargs)
                    traced.assert_called()
                    traced.reset_mock()
                    # The metadata may overestimate KV length or reserve extra
                    # table rows. Both are usable by the paged Triton fallback.
                    starts[1] = 7
                    lengths.fill_(page + 1)
                    ref = ref_paged_attn(
                        q[:7].float(),
                        k.float(),
                        v.float(),
                        [7],
                        [page + 1],
                        table,
                        dim**-0.5,
                    )
                    for overrides in (
                        {"max_seqlen_k": 3 * page + 1},
                        {"block_table": table.expand(2, -1)},
                    ):
                        out.fill_(17)
                        unified_attention(**(kwargs | overrides))
                        torch.testing.assert_close(
                            out[:7].float(), ref, atol=2e-4, rtol=0.01
                        )
                        assert (out[7:] == 17).all().item()
                    traced.assert_not_called()
                    starts[1] = query_cap
                    lengths.fill_(1)
            elif query_cap == 4:
                op = torch.ops._C.pascal_mtp_attention
                with patch.object(
                    torch.ops._C, "pascal_mtp_attention", wraps=op
                ) as traced:
                    unified_attention(**kwargs)
                    traced.assert_called()
            else:
                unified_attention(**kwargs)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            unified_attention(**kwargs)
        original = cache.clone()
        replays = [(0, 0), (query_cap, 1), (1, page), (min(query_cap, 3), page + 1)]
        if query_cap > 4:
            # Cross the 1024-token query and KV tiles in the same capture.
            replays.extend([(query_cap, 2 * page + 1), (257, page + 3)])
        for count, length in replays:
            table.copy_(table.roll(1, dims=1))
            cache.copy_(original)
            if length % page:
                cache[table[0, length // page].long(), length % page :].fill_(
                    float("nan")
                )
            starts[1] = count
            lengths.fill_(length)
            out.fill_(17)
            graph.replay()
            if count:
                keys = k[table[0].long()].reshape(-1, dim)[:length].float()
                values = v[table[0].long()].reshape(-1, dim)[:length].float()
                scores = (q[:count].float() @ keys.T) * dim**-0.5
                visible = length - count + torch.arange(count)[:, None, None]
                probs = scores.masked_fill(
                    torch.arange(length) > visible, -torch.inf
                ).softmax(-1)
                reference = probs.nan_to_num() @ values
                torch.testing.assert_close(
                    out[:count].float(), reference, atol=2e-4, rtol=0.01
                )
            assert (out[count:] == 17).all().item()


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or current_platform.get_device_capability() not in ((6, 0), (6, 1)),
    reason="requires SM60/61 batched prefill",
)
@pytest.mark.parametrize("batch", [2, 4])
@pytest.mark.parametrize("heads,page", [(6, 800), (4, 544)])
def test_pascal_batched_prefill_graph_replay(batch: int, heads: int, page: int) -> None:
    """Packed requests retain separate KV pages when their lengths change on replay."""
    with torch.device("cuda"):
        set_random_seed(63)
        dim = 256
        queries = [1025, 255, 5, 7][:batch]
        kv = [2 * page + 2, 3 * page + 1, 149, 3 * page - 89][:batch]
        capacity = sum(queries)
        q = torch.randn(capacity, heads, dim + 1, dtype=torch.float16)[..., 1:]
        out_storage = torch.full((capacity, heads, dim + 2), 17, dtype=torch.float16)
        out = out_storage[..., 1:-1]
        # Row stride 5 for four logical pages; K and V share interleaved storage.
        table = torch.empty(batch, 5, dtype=torch.int32)[:, 1:]
        table.copy_(torch.randperm(batch * 4).view(batch, 4))
        cache = torch.randn(batch * 4, page, 1, 2 * dim, dtype=torch.float16)
        k, v = cache.split(dim, dim=-1)
        for i in range(batch):
            v[table[i].long()] += i * 2  # A wrong sequence has a distinct value range.
        original = cache.clone()
        starts = torch.tensor([0, *accumulate(queries)], dtype=torch.int32)
        lengths = torch.tensor(kv, dtype=torch.int32)
        kwargs = dict(
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=starts,
            max_seqlen_q=1025,
            seqused_k=lengths,
            max_seqlen_k=3 * page + 1,
            softmax_scale=dim**-0.5,
            causal=True,
            window_size=(-1, -1),
            block_table=table,
            softcap=0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
        )
        metadata = (tuple(queries), tuple(kv))
        op = torch.ops._C.pascal_prefill_attention_multi
        inputs = (out, q, k, v, table, starts, lengths)
        with patch.object(
            torch.ops._C, "pascal_prefill_attention_multi", wraps=op
        ) as traced:
            unified_attention(**kwargs, pascal_prefill_metadata=metadata)
            traced.assert_called()
            traced.reset_mock()
            # Missing host bounds must use Triton. The public graph also leaves
            # routing dynamic when device lengths change without a new host call.
            unified_attention(**kwargs)
            public = torch.cuda.CUDAGraph()
            with torch.cuda.graph(public):
                unified_attention(**kwargs, pascal_prefill_metadata=metadata)
            traced.assert_not_called()
        native = torch.cuda.CUDAGraph()
        with torch.cuda.graph(native):
            op(*inputs, queries, kv, dim**-0.5)

        for qs, lens in (
            (queries, kv),
            ([1, 129, 5, 0][:batch], [2 * page + 2, 3 * page + 1, 19, 0][:batch]),
            ([0, 255, 1, 7][:batch], [0, page + 1, 149, 2 * page + 1][:batch]),
        ):
            table.copy_(table.roll(1, dims=1))
            cache.copy_(original)
            for seq, length in enumerate(lens):
                if length % page:
                    physical = table[seq, length // page].long()
                    cache[physical, length % page :].fill_(float("nan"))
            starts.copy_(torch.tensor([0, *accumulate(qs)], dtype=torch.int32))
            lengths.copy_(torch.tensor(lens, dtype=torch.int32))
            ref = ref_paged_attn(
                q.float(), k.float(), v.float(), qs, lens, table, dim**-0.5
            )
            for graph in (native, public):
                out_storage.fill_(17)
                graph.replay()
                torch.testing.assert_close(
                    out[: sum(qs)].float(), ref, atol=8e-4, rtol=0.003
                )
                assert (out[sum(qs) :] == 17).all()
                assert (out_storage[..., (0, -1)] == 17).all()

        with pytest.raises(
            RuntimeError, match="invalid Pascal prefill sequence bounds"
        ):
            op(*inputs, queries[:-1], kv, dim**-0.5)
        with pytest.raises(RuntimeError, match="invalid Pascal prefill paged metadata"):
            op(*inputs, queries, [4 * page + 1] * batch, dim**-0.5)


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or current_platform.get_device_capability() not in ((6, 0), (6, 1)),
    reason="requires the SM60/61 prefill operator",
)
@pytest.mark.parametrize("heads,page", [(6, 800), (4, 544)])
def test_pascal_prefill_operator_metadata(heads: int, page: int) -> None:
    """The mutating operator traces as void and rejects malformed page metadata."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    op = torch.ops._C.pascal_prefill_attention
    with torch.device("cuda"):
        q = torch.empty(9, heads, 256, dtype=torch.float16)
        k, v = torch.empty(2, page, 1, 512, dtype=torch.float16).split(256, dim=-1)
        out = torch.empty_like(q)
        table = torch.tensor([[1, 0]], dtype=torch.int32)
        starts = torch.tensor([0, 9], dtype=torch.int32)
        lengths = torch.tensor([page + 1], dtype=torch.int32)
        tensors = (out, q, k, v, table, starts, lengths)
        with FakeTensorMode() as mode:
            fake = [mode.from_tensor(t) for t in tensors]
            assert op(*fake, page + 1, 0.0625) is None
            assert (
                torch.ops._C.pascal_prefill_attention_multi(
                    *fake[:4],
                    fake[4].new_empty((2, 2)),
                    fake[5].new_empty(3),
                    fake[6].new_empty(2),
                    [5, 4],
                    [page + 1, page - 1],
                    0.0625,
                )
                is None
            )
        with pytest.raises(RuntimeError, match="invalid Pascal prefill paged metadata"):
            op(out, q, k, v, table, starts, lengths.long(), page + 1, 0.0625)
        with pytest.raises(RuntimeError, match="invalid Pascal prefill paged metadata"):
            op(out, q, k, v, table, starts[:1], lengths, page + 1, 0.0625)

        with pytest.raises(RuntimeError, match="invalid Pascal prefill paged metadata"):
            op(out, q, k, v, table[:, :1], starts, lengths, page + 1, 0.0625)


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or current_platform.get_device_capability() not in ((6, 0), (6, 1)),
    reason="requires SM60/61 prefill routing",
)
@pytest.mark.parametrize("heads,page", [(4, 800), (6, 544)])
def test_pascal_prefill_unvalidated_head_page_pair_falls_back(
    heads: int, page: int
) -> None:
    """Unvalidated head/page pairs retain the Triton prefill fallback."""
    with torch.device("cuda"):
        set_random_seed(381)
        q = torch.randn(129, heads, 256, dtype=torch.float16)
        k, v = torch.randn(2, page, 1, 512, dtype=torch.float16).split(256, dim=-1)
        table = torch.tensor([[1], [0]], dtype=torch.int32)
        starts = torch.tensor([0, 128, 129], dtype=torch.int32)
        lengths = torch.tensor([133, 7], dtype=torch.int32)
        out = torch.empty_like(q)
        with patch.object(torch.ops._C, "pascal_prefill_attention_multi") as native:
            unified_attention(
                q=q,
                k=k,
                v=v,
                out=out,
                cu_seqlens_q=starts,
                max_seqlen_q=128,
                seqused_k=lengths,
                max_seqlen_k=133,
                softmax_scale=256**-0.5,
                causal=True,
                window_size=(-1, -1),
                block_table=table,
                softcap=0,
                q_descale=None,
                k_descale=None,
                v_descale=None,
                pascal_prefill_metadata=((128, 1), (133, 7)),
            )
            native.assert_not_called()
        ref = ref_paged_attn(
            q.float(), k.float(), v.float(), [128, 1], [133, 7], table, 256**-0.5
        )
        torch.testing.assert_close(out.float(), ref, atol=8e-4, rtol=0.003)


@pytest.mark.parametrize(
    "seq_lens", [[(1, 1328), (5, 18), (129, 463)], [(1, 523), (1, 37), (1, 2011)]]
)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("seq_threshold_3D", SEQ_THRESHOLD_3D_VALUES)
@torch.inference_mode()
def test_triton_unified_attn_bf16_query_fp8_kv(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    block_size: int,
    num_blocks: int,
    seq_threshold_3D: int,
) -> None:
    """Test bf16 Q with FP8 per-tensor KV cache (dequant via _cast_kv_tile)."""
    torch.set_default_device(DEVICE_TYPE)
    set_random_seed(0)

    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    window_size = (-1, -1)
    scale = head_size**-0.5

    dtype = torch.bfloat16
    query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
    )
    value_cache = torch.randn_like(key_cache)

    k_scale = torch.tensor(0.5, dtype=torch.float32)
    v_scale = torch.tensor(0.25, dtype=torch.float32)
    fp8_key_cache = (key_cache / k_scale).to(FP8_DTYPE)
    fp8_value_cache = (value_cache / v_scale).to(FP8_DTYPE)

    scale_shape = (num_seqs, num_kv_heads)
    k_descale = torch.full(scale_shape, k_scale.item(), dtype=torch.float32)
    v_descale = torch.full(scale_shape, v_scale.item(), dtype=torch.float32)

    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )
    kv_lens_t = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (num_seqs, max_num_blocks_per_seq), dtype=torch.int32
    )

    output = torch.empty_like(query)

    num_par_softmax_segments = 16
    head_size_padded = next_power_of_2(head_size)
    softmax_segm_output = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments, head_size_padded),
        dtype=torch.float32,
    )
    softmax_segm_max = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )
    softmax_segm_expsum = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )

    unified_attention(
        q=query,
        k=fp8_key_cache,
        v=fp8_value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens_t,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=0,
        q_descale=None,
        k_descale=k_descale,
        v_descale=v_descale,
        seq_threshold_3D=seq_threshold_3D,
        num_par_softmax_segments=num_par_softmax_segments,
        softmax_segm_output=softmax_segm_output,
        softmax_segm_max=softmax_segm_max,
        softmax_segm_expsum=softmax_segm_expsum,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
    )

    atol, rtol = 1.5e-1, 1.5e-1
    (
        torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol),
        f"{torch.max(torch.abs(output - ref_output))}",
    )


@pytest.mark.parametrize(
    "seq_lens",
    [
        [(1, 1328), (5, 18), (129, 463)],
        [(1, 523), (1, 37), (1, 2011)],
        [(1, 1)] * 533,
        [(533, 533)] * 533,
    ],
)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("sliding_window", [None, 64, 128, 256])
@pytest.mark.parametrize("soft_cap", [None, 50.0])
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("seq_threshold_3D", SEQ_THRESHOLD_3D_VALUES)
@torch.inference_mode()
def test_triton_unified_attn_fp16_input_fp8_output(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    sliding_window: int | None,
    block_size: int,
    soft_cap: float | None,
    num_blocks: int,
    seq_threshold_3D: int,
) -> None:
    """Test with fp16 input and fp8 output using output_scale."""
    torch.set_default_device(DEVICE_TYPE)

    set_random_seed(0)
    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    window_size = (sliding_window - 1, 0) if sliding_window is not None else (-1, -1)
    scale = head_size**-0.5

    dtype = torch.float16
    query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
    )
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )
    kv_lens_tensor = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (num_seqs, max_num_blocks_per_seq), dtype=torch.int32
    )

    output = torch.empty(sum(query_lens), num_query_heads, head_size, dtype=FP8_DTYPE)

    output_scale = torch.tensor(0.5, dtype=torch.float32)

    num_par_softmax_segments = 16
    head_size_padded = next_power_of_2(head_size)
    softmax_segm_output = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments, head_size_padded),
        dtype=torch.float32,
    )
    softmax_segm_max = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )
    softmax_segm_expsum = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )

    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens_tensor,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=soft_cap if soft_cap is not None else 0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        output_scale=output_scale,
        seq_threshold_3D=seq_threshold_3D,
        num_par_softmax_segments=num_par_softmax_segments,
        softmax_segm_output=softmax_segm_output,
        softmax_segm_max=softmax_segm_max,
        softmax_segm_expsum=softmax_segm_expsum,
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
    )

    output_fp16 = output.to(torch.float32) * output_scale.item()
    output_fp16 = output_fp16.to(torch.float16)

    atol, rtol = 2e-1, 2e-1
    (
        torch.testing.assert_close(output_fp16, ref_output, atol=atol, rtol=rtol),
        f"{torch.max(torch.abs(output_fp16 - ref_output))}",
    )


# USE_TD path covers two head-size regimes:
# - pow2 (HEAD_SIZE == HEAD_SIZE_PADDED): full TD path including Q/O.
# - non-pow2 (96, HEAD_SIZE_PADDED=128): gates USE_TD_QO off — Q load
#   and output store fall back to pointer path, KV tile TD load remains.
# The non-pow2 case mirrors real models like Phi-3-mini (head_size=96).
HEAD_SIZES_USE_TD = [128, 256, 96]


def _run_use_td_case(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    block_size: int,
    sliding_window: int | None,
    soft_cap: float | None,
    seq_threshold_3D: int,
    dtype: torch.dtype = torch.bfloat16,
    num_blocks: int = 2048,
) -> None:
    """Shared driver for the USE_TD test cases.

    Runs ``unified_attention(..., use_td=True)`` and compares against the
    reference paged-attention implementation that the sibling non-TD
    tests use.
    """
    torch.set_default_device(DEVICE_TYPE)
    set_random_seed(0)

    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads, num_kv_heads = num_heads
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    window_size = (sliding_window - 1, 0) if sliding_window is not None else (-1, -1)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens), num_query_heads, head_size, dtype=dtype)
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype
    )
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(
        dim=0, dtype=torch.int32
    )
    kv_lens_tensor = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (num_seqs, max_num_blocks_per_seq), dtype=torch.int32
    )

    output = torch.empty_like(query)

    num_par_softmax_segments = 16
    head_size_padded = next_power_of_2(head_size)
    softmax_segm_output = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments, head_size_padded),
        dtype=torch.float32,
    )
    softmax_segm_max = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )
    softmax_segm_expsum = torch.empty(
        (seq_threshold_3D, num_query_heads, num_par_softmax_segments),
        dtype=torch.float32,
    )

    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=output,
        cu_seqlens_q=cu_query_lens,
        seqused_k=kv_lens_tensor,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=window_size,
        block_table=block_tables,
        softcap=soft_cap if soft_cap is not None else 0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        seq_threshold_3D=seq_threshold_3D,
        num_par_softmax_segments=num_par_softmax_segments,
        softmax_segm_output=softmax_segm_output,
        softmax_segm_max=softmax_segm_max,
        softmax_segm_expsum=softmax_segm_expsum,
        use_td=True,
    )

    ref_output = ref_paged_attn(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
    )
    torch.testing.assert_close(output, ref_output, atol=1.5e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "seq_lens", [[(1, 1328), (5, 18), (129, 463)], [(1, 523), (1, 37), (1, 2011)]]
)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES_USE_TD)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("sliding_window", [None, 128])
@pytest.mark.parametrize("soft_cap", [None, 50.0])
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("seq_threshold_3D", SEQ_THRESHOLD_3D_VALUES)
@torch.inference_mode()
def test_triton_unified_attn_use_td(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    sliding_window: int | None,
    block_size: int,
    soft_cap: float | None,
    num_blocks: int,
    seq_threshold_3D: int,
) -> None:
    """Exercise the USE_TD (tensor-descriptor) Q/K/V load/store path.

    Covers both 2D and 3D kernels via ``seq_threshold_3D``. Two routes
    to the USE_TD_QO=False fallback (pointer path for Q/O with TD still
    active for KV tile loads):

    - non-pow2 ``num_queries_per_kv`` via ``NUM_HEADS`` entry ``(5, 1)``,
    - non-pow2 ``head_size`` via ``HEAD_SIZES_USE_TD`` entry ``96``.
    """
    _run_use_td_case(
        seq_lens=seq_lens,
        num_heads=num_heads,
        head_size=head_size,
        block_size=block_size,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        seq_threshold_3D=seq_threshold_3D,
        num_blocks=num_blocks,
    )


# Prefill-heavy shape: long query drives the prefill kernel path where
# ``_get_tile_size`` returns 32, which exceeds block_size=16 and must be
# clamped by the fix in 'clamp TILE_SIZE to block_size when USE_TD'.
# Only the prefill launch exercises the clamp, so parameterize only over
# the (num_heads, seq_threshold_3D=0) combinations needed to cover it.
@pytest.mark.parametrize("num_heads", [(4, 4), (5, 1)])
@torch.inference_mode()
def test_triton_unified_attn_use_td_tile_clamp(
    num_heads: tuple[int, int],
) -> None:
    """Regression guard: ``USE_TD`` needs ``BLOCK_SIZE % TILE_SIZE == 0``.

    With ``block_size=16`` and ``head_size=128`` (non-Gemma3),
    ``_get_tile_size`` returns 32 for prefill, which violates the
    ``USE_TD`` constraint unless clamped to ``block_size``.  Without
    the clamp the triton kernel ``static_assert`` fires at compile time.
    """
    _run_use_td_case(
        seq_lens=[(256, 256), (128, 128)],
        num_heads=num_heads,
        head_size=128,
        block_size=16,
        sliding_window=None,
        soft_cap=None,
        seq_threshold_3D=0,
    )


@triton.jit
def _softcap_probe_kernel(
    scores_ptr,
    out_ptr,
    numel,
    soft_cap,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    scores = tl.load(scores_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, apply_softcap(scores, soft_cap), mask=mask)


@torch.inference_mode()
def test_softcap_does_not_overflow_on_large_scores() -> None:
    """Scores above ~88 * soft_cap must not overflow to inf/NaN.

    The exp-based softcap computes ``(exp(y) - exp(-y)) / (exp(y) + exp(-y))``
    with ``y = S / soft_cap``. For ``|y| > ~88`` the exponentials overflow to
    ``inf`` and the ratio becomes ``inf / inf = NaN``, poisoning the whole
    attention row. Gemma-2 style models use ``attn_logit_softcapping = 50``,
    so scores above 4400 are in range for their large attention logits.
    """
    soft_cap = 50.0
    scores = torch.tensor(
        [1.0, 100.0, 1000.0, 3000.0, 5000.0, 10000.0, -1.0, -10000.0, 4400.0],
        device=DEVICE_TYPE,
        dtype=torch.float32,
    )
    out = torch.empty_like(scores)
    _softcap_probe_kernel[(1,)](scores, out, scores.numel(), soft_cap, BLOCK=16)
    ref = soft_cap * torch.tanh(scores / soft_cap)
    assert torch.isfinite(out).all(), out
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)


def _make_pascal_scratch_builder(
    capability,
    heads=6,
    page=800,
    kv_heads=1,
    dim=256,
    max_seqs=1,
    capture_sizes=(1, 2, 4, 8),
    device="cpu",
):
    from types import SimpleNamespace

    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.backends import triton_attn

    model = SimpleNamespace(
        get_num_attention_heads=lambda _: heads,
        get_num_kv_heads=lambda _: kv_heads,
        get_head_size=lambda: dim,
        rswa_window=None,
    )
    config = SimpleNamespace(
        model_config=model,
        parallel_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=max_seqs),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=list(capture_sizes),
        ),
        speculative_config=None,
    )
    platform = SimpleNamespace(
        is_cuda=lambda: capability is not None,
        get_device_capability=lambda: capability,
        is_device_capability=lambda cap: cap == capability,
    )
    with (
        patch.object(triton_attn, "current_platform", platform),
        patch.object(
            triton_attn, "get_num_attention_heads_from_layers", return_value=0
        ),
    ):
        builder = triton_attn.TritonAttentionMetadataBuilder(
            SimpleNamespace(block_size=page), [], config, torch.device(device)
        )
    return builder, config


@pytest.mark.parametrize(
    "capability,heads,page,kv_heads,dim,max_seqs,capture_max,rows",
    [
        ((6, 0), 6, 800, 1, 256, 1, 8, 32),
        ((6, 1), 6, 800, 1, 256, 1, 8, 32),
        ((6, 0), 4, 544, 1, 256, 1, 8, 32),
        ((6, 1), 4, 544, 1, 256, 1, 8, 32),
        ((6, 2), 6, 800, 1, 256, 1, 8, 8),
        ((7, 5), 6, 800, 1, 256, 1, 8, 8),
        (None, 6, 800, 1, 256, 1, 8, 8),
        ((6, 1), 6, 800, 2, 256, 1, 8, 8),
        ((6, 1), 6, 800, 1, 128, 1, 8, 8),
        ((6, 1), 6, 544, 1, 256, 1, 8, 8),
        ((6, 1), 4, 800, 1, 256, 1, 8, 8),
        ((6, 1), 8, 800, 1, 256, 1, 8, 8),
        ((6, 1), 6, 800, 1, 256, 2, 8, 8),
        ((6, 1), 6, 800, 1, 256, 4, 8, 8),
        ((6, 0), 6, 800, 1, 256, 4, 8, 8),
        ((6, 1), 6, 800, 1, 256, 1, 64, 64),
    ],
)
def test_pascal_c1_mtp_scratch_preserves_dispatch(
    capability, heads, page, kv_heads, dim, max_seqs, capture_max, rows
):
    """Provision Q4 native scratch without widening multi-request dispatch."""
    sizes = (1, 2, 4, capture_max)
    builder, config = _make_pascal_scratch_builder(
        capability, heads, page, kv_heads, dim, max_seqs, sizes
    )
    assert builder.seq_threshold_3D == capture_max
    assert config.compilation_config.cudagraph_capture_sizes == list(sizes)
    assert config.scheduler_config.max_num_seqs == max_seqs
    assert builder.num_par_softmax_segments == 16
    assert builder.softmax_segm_output.shape == (rows, heads, 16, dim)
    assert builder.softmax_segm_max.shape == (rows, heads, 16)
    for tensor in (
        builder.softmax_segm_output,
        builder.softmax_segm_max,
        builder.softmax_segm_expsum,
    ):
        assert tensor.device.type == "cpu"
        assert tensor.dtype == torch.float32 and tensor.is_contiguous()


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or current_platform.get_device_capability() not in ((6, 0), (6, 1)),
    reason="requires SM60/61 single-request MTP attention",
)
@pytest.mark.parametrize("heads,page", [(6, 800), (4, 544)])
def test_pascal_c1_mtp_small_capture_native_graph(heads, page):
    """Use production builder scratch for native Q4 and dynamic graph replay."""
    device = torch.device("cuda")
    builder, _ = _make_pascal_scratch_builder(
        current_platform.get_device_capability(), heads, page, device=device
    )
    assert builder.seq_threshold_3D == 8
    assert builder.softmax_segm_output.shape[0] == 32
    set_random_seed(617)
    q = torch.randn(4, heads, 256, device=device, dtype=torch.float16)
    cache = torch.randn(3, page, 1, 512, device=device, dtype=torch.float16)
    k, v = cache.split(256, dim=-1)
    table = torch.tensor([[2, 0, 1]], dtype=torch.int32, device=device)
    starts = torch.tensor([0, 4], dtype=torch.int32, device=device)
    lengths = torch.ones(1, dtype=torch.int32, device=device)
    out = torch.empty_like(q)
    kwargs = dict(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=starts,
        max_seqlen_q=4,
        seqused_k=lengths,
        max_seqlen_k=2 * page + 1,
        softmax_scale=256**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=table,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        seq_threshold_3D=builder.seq_threshold_3D,
        num_par_softmax_segments=builder.num_par_softmax_segments,
        softmax_segm_output=builder.softmax_segm_output,
        softmax_segm_max=builder.softmax_segm_max,
        softmax_segm_expsum=builder.softmax_segm_expsum,
    )
    op = torch.ops._C.pascal_mtp_attention
    with patch.object(torch.ops._C, "pascal_mtp_attention", wraps=op) as native:
        unified_attention(**kwargs)
        native.assert_called()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        unified_attention(**kwargs)
    original = cache.clone()
    for count, length in [(0, 0), (4, 1), (4, 2 * page + 1), (2, page + 3)]:
        cache.copy_(original)
        table.copy_(table.roll(1, dims=1))
        if length % page:
            cache[table[0, length // page].long(), length % page :].fill_(float("nan"))
        starts[1] = count
        lengths.fill_(length)
        out.fill_(17)
        graph.replay()
        if count:
            keys = k[table[0].long()].reshape(-1, 256)[:length].float()
            values = v[table[0].long()].reshape(-1, 256)[:length].float()
            scores = (q[:count].float() @ keys.T) * 256**-0.5
            visible = length - count + torch.arange(count, device=device)[:, None, None]
            probs = scores.masked_fill(
                torch.arange(length, device=device) > visible, -torch.inf
            ).softmax(-1)
            reference = probs.nan_to_num() @ values
            torch.testing.assert_close(
                out[:count].float(), reference, atol=2e-4, rtol=0.01
            )
        assert (out[count:] == 17).all().item()
