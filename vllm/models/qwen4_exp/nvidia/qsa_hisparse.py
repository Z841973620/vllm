# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA compressed-block expansion shared by paged attention readers."""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from .ops.qsa_indexer import (
    qsa_selected_tokens,
    qsa_selection_count,
    qsa_selection_width,
)


@triton.jit
def _expand_qsa_indices_kernel(
    block_indices_ptr,
    query_positions_ptr,
    output_ptr,
    valid_counts_ptr,
    stride_blocks_row,
    stride_output_row,
    stride_counts_row,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    OUTPUT_WIDTH: tl.constexpr = BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    query_position = tl.load(query_positions_ptr + row)
    token = qsa_selected_tokens(
        block_indices_ptr + row * stride_blocks_row,
        query_position,
        columns,
        BLOCK_TOPK,
        COMPRESS_RATIO,
    )
    tl.store(
        output_ptr + row * stride_output_row + columns,
        token,
        mask=columns < OUTPUT_WIDTH,
    )
    if valid_counts_ptr is not None and tl.program_id(1) == 0:
        tl.store(
            valid_counts_ptr + row * stride_counts_row,
            qsa_selection_count(query_position, BLOCK_TOPK, COMPRESS_RATIO),
        )
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    compress_ratio: int,
    out: torch.Tensor,
    *,
    valid_counts_out: torch.Tensor | None = None,
) -> None:
    """Expand compressed blocks and open-group causal tail for HiSparse / FlashInfer."""
    block_topk = block_indices.shape[1]
    output_width = qsa_selection_width(block_topk, compress_ratio)
    assert block_indices.shape == (query_positions.numel(), block_topk)
    assert block_indices.stride(1) == 1 and out.stride(1) == 1
    assert out.shape == (block_indices.shape[0], output_width)
    if valid_counts_out is not None:
        assert valid_counts_out.shape == (block_indices.shape[0],)
    column_block = 256
    grid = (block_indices.shape[0], triton.cdiv(output_width, column_block))
    _expand_qsa_indices_kernel[grid](
        block_indices,
        query_positions,
        out,
        valid_counts_out,
        block_indices.stride(0),
        out.stride(0),
        valid_counts_out.stride(0) if valid_counts_out is not None else 0,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        COLUMN_BLOCK=column_block,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=4,
    )
