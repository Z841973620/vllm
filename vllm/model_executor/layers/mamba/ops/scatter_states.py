# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch

from vllm.model_executor.warmup.jit_warmup import WarmupIntRange
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    DispatchSpec,
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


# See _gather_initial_states_kernel.
@triton.jit(
    do_not_specialize=["state_ptr", "stride_state_batch", "stride_indices"],
    do_not_specialize_on_alignment=["indices_ptr"],
)
def _scatter_states_kernel(
    state_ptr,
    src_ptr,
    indices_ptr,
    stride_state_batch,
    stride_src_batch,
    stride_indices,
    row_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
    ALIGNED_STATE: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    block_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_size

    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    state_idx = tl.load(indices_ptr + batch_idx * stride_indices).to(tl.int64)
    # Capture and padding rows can contain NaNs. The null block is shared
    # with attention layers that read evicted sliding-window pages under mask.
    mask = mask & (state_idx != NULL_BLOCK_ID)
    state_row = state_ptr + state_idx * stride_state_batch
    if ALIGNED_STATE:
        state_row = tl.multiple_of(state_row, 16)
    values = tl.load(src_ptr + batch_idx * stride_src_batch + offsets, mask=mask)
    tl.store(state_row + offsets, values, mask=mask)


def _scatter_states_warmup_inputs(
    *,
    state_shape: tuple[int, ...],
    state_dtype: torch.dtype,
    indices_dtype: torch.dtype,
    max_num_tokens: int,
) -> dict[str, object]:
    num_tokens: Any = WarmupIntRange(1, max_num_tokens + 1)
    return dict(
        state=TritonWarmupTensor(
            state_dtype,
            shape=(1,) + state_shape,
        ),
        src=TritonWarmupTensor(
            state_dtype,
            shape=(num_tokens,) + state_shape,
        ),
        indices=TritonWarmupTensor(
            indices_dtype,
            shape=(num_tokens,),
        ),
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_scatter_states_kernel,
    warmup_inputs=_scatter_states_warmup_inputs,
)
def scatter_states(
    state: torch.Tensor,
    src: torch.Tensor,
    indices: torch.Tensor,
) -> DispatchSpec:
    """Scatter ``src`` rows into ``state`` at ``indices`` (in place).

    Equivalent to ``state[indices] = src`` but non-atomic and bandwidth-bound,
    since mamba cache slots are unique per sequence. Skip padded and dummy
    rows targeting ``NULL_BLOCK_ID``. ``gather_initial_states`` is the read side.
    """
    assert state.ndim >= 2
    assert state.is_cuda or state.is_xpu
    assert src.ndim == state.ndim
    assert indices.ndim == 1
    assert indices.device == state.device
    assert src.shape[1:] == state.shape[1:]
    assert src.shape[0] == indices.shape[0]
    assert indices.dtype in (torch.int32, torch.int64)

    row_size = state[0].numel()
    assert state[0].is_contiguous()
    assert src[0].is_contiguous()
    block_size = min(triton.next_power_of_2(row_size), 1024)
    grid = (triton.cdiv(row_size, block_size), indices.numel())
    return grid, dict(
        stride_state_batch=state.stride(0),
        stride_src_batch=src.stride(0),
        stride_indices=indices.stride(0),
        row_size=row_size,
        BLOCK_SIZE=block_size,
        num_warps=8,
        launch_pdl=current_platform.is_arch_support_pdl(),
        ALIGNED_STATE=(
            state.storage_offset() * state.element_size() % 16 == 0
            and state.stride(0) * state.element_size() % 16 == 0
        ),
        NULL_BLOCK_ID=NULL_BLOCK_ID,
    )
