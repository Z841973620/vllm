# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Private physical KV blocks for parallel, equal-length DFlash2 branches."""

from math import prod
from typing import NamedTuple

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    CircularBufferSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)

logger = init_logger(__name__)


def _group_plan(group: KVCacheGroupSpec, depth: int) -> tuple[int, int, int]:
    """Return (block size, maximum number of writable blocks, addressing mode)."""
    spec = group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        spec = spec.first_spec
    if group.host_resident:
        raise ValueError("DFlash2 tree verification requires device KV groups")
    if isinstance(spec, CircularBufferSpec):
        return spec.block_size, 1, 2
    if isinstance(spec, MambaSpec):
        if spec.mamba_cache_mode not in ("align", "none"):
            raise ValueError("DFlash2 trees support Mamba align and none modes")
        # Preserve both the previous accepted state and every speculative slot.
        mode = 1 if spec.mamba_cache_mode == "align" else 2
        return spec.block_size, 1 + spec.num_speculative_blocks, mode
    if isinstance(spec, AttentionSpec):
        # The first of depth+1 query tokens can be the last token in a block.
        return spec.block_size, 1 + cdiv(depth, spec.block_size), 0
    raise ValueError(f"Unsupported DFlash2 tree cache type: {type(spec).__name__}")


def tree_scratch_blocks(groups: list[KVCacheGroupSpec], width: int, depth: int) -> int:
    """Upper bound for the scheduler, before the worker identifies draft layers."""
    if width == 1:
        return 0
    return (width - 1) * sum(_group_plan(g, depth)[1] for g in groups if g.layer_names)


class _Region(NamedTuple):
    """One contiguous copy within a block, in pool elements."""

    slot_index: int
    # 0 = fixed slot, 1 = accepted recurrent state, 2 = prefix checkpoint
    selector: int
    alignment: int
    start: int
    length: int


def _compact_regions(
    group: KVCacheGroupSpec,
    layers: dict[str, tuple[int, int]],
    base: int,
    span: int,
    query: int,
    stride: int,
    unit: int,
) -> list[_Region] | None:
    """Trim padding only for known block-outer, layer-contiguous layouts."""
    if group.interleaved_kernel_block_size is not None:
        return None
    spec = group.kv_cache_spec
    regions = []
    end = 0
    for name in group.layer_names:
        layer = (
            spec.kv_cache_specs[name]
            if isinstance(spec, UniformTypeKVCacheSpecs)
            else spec
        )
        offset, pitch = layers.get(name, (-1, -1))
        if (
            offset < 0
            or offset % unit
            or pitch < layer.page_size_bytes
            or offset + layer.page_size_bytes > stride
        ):
            return None
        if isinstance(layer, AttentionSpec):
            end = max(end, offset + layer.page_size_bytes)
            continue
        if not isinstance(layer, MambaSpec) or span != query:
            return None

        # MambaBase.bind_kv_cache packs conv and recurrent state in that
        # order. All speculative conv updates share the window in slot zero.
        if layer.mamba_type == MambaAttentionBackendEnum.GDN_ATTN:
            if len(layer.shapes) != 2:
                return None
        elif (
            layer.mamba_type != MambaAttentionBackendEnum.SHORT_CONV
            or len(layer.shapes) != 1
        ):
            return None
        conv = prod(layer.shapes[0]) * get_dtype_size(layer.dtypes[0])
        recurrent = layer.real_page_size_bytes - conv
        if conv % unit or recurrent % unit:
            return None
        regions.append(_Region(base, 0, 0, offset // unit, conv // unit))
        if recurrent:
            start = (offset + conv) // unit
            regions.append(_Region(base, 1, 0, start, recurrent // unit))
            if layer.mamba_cache_mode == "align":
                regions.append(
                    _Region(base, 2, layer.block_size, start, recurrent // unit)
                )
    if end:
        if regions or end % unit:
            return None
        return [_Region(base + i, 0, 0, 0, end // unit) for i in range(span)]
    return regions


@triton.jit
def _fork_tables_kernel(
    metadata,
    slots,
    seq_lens,
    sources,
    slot_stride,
    scratch_start,
    branch_stride,
    QUERY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # The gathered block tables are persistent inputs to attention and the
    # aligned-state index kernel. Patch only the extra rows, in place.
    meta = metadata + tl.program_id(0) * 8
    branch = tl.program_id(1) + 1
    table = tl.load(meta).to(tl.pointer_type(tl.int32))
    stride = tl.load(meta + 1)
    columns = tl.load(meta + 2).to(tl.int32)
    group = tl.load(meta + 3)
    bs = tl.load(meta + 4).to(tl.int32)
    span = tl.load(meta + 5).to(tl.int32)
    mode = tl.load(meta + 6).to(tl.int32)
    base = tl.load(meta + 7).to(tl.int32)
    dst = scratch_start + (branch - 1) * branch_stride + base
    end = tl.load(seq_lens)
    last = (end - 1) // bs
    # Attention starts at the first query. Mamba align starts at the last
    # query's state block after preprocessing. Rings and Mamba none use col 0.
    first = tl.where(mode == 0, (end - QUERY) // bs, tl.where(mode == 1, last, 0))
    i = tl.arange(0, BLOCK)
    col = first + i
    used = (i < span) & (col >= 0) & (col < columns) & ((mode != 0) | (col <= last))
    src = tl.load(table + col, mask=used, other=0)
    valid = (src > 0) & (src < scratch_start)
    if branch == 1:
        tl.store(sources + base + i, tl.where(valid, src, 0), mask=i < span)
    tl.store(table + branch * stride + col, dst + i, mask=used & valid)

    # Use manager block coordinates, even for interleaved kernel pages. Keep
    # padding (including a ring's disabled slot mapping) and null blocks inert.
    row = slots + group * slot_stride
    position = end - QUERY + i
    token_col = position // bs
    mapped = (
        (token_col >= 0)
        & (token_col >= first)
        & (token_col < first + span)
        & (token_col < columns)
    )
    src_id = tl.load(table + token_col, mask=(i < QUERY) & mapped, other=0)
    slot = tl.load(row + i, mask=i < QUERY, other=-1)
    writable = (src_id > 0) & (src_id < scratch_start) & (slot >= 0)
    new_slot = (dst.to(tl.int64) + (token_col - first)) * bs + position % bs
    tl.store(row + branch * QUERY + i, tl.where(writable, new_slot, -1), mask=i < QUERY)


@triton.jit
def _copy_blocks_kernel(
    pool,
    sources,
    winner,
    regions,
    counts,
    idx_mapping,
    seq_lens,
    scratch_start,
    branch_stride,
    QUERY: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    STRIDE: tl.constexpr,
    SEGMENTS: tl.constexpr,
    WIDTH: tl.constexpr,
    COMMIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if COMMIT:
        branch = tl.load(winner).to(tl.int32)
        if (branch <= 0) | (branch >= WIDTH):
            return
    else:
        branch = tl.program_id(2) + 1

    row = tl.program_id(1)
    if regions is not None:
        desc = regions + row * 5
        index = tl.load(desc)
        selector = tl.load(desc + 1)
        begin = tl.load(desc + 3)
        length = tl.load(desc + 4)
        if selector != 0:
            if COMMIT:
                accepted = tl.load(counts)
            else:
                accepted = tl.load(counts + tl.load(idx_mapping))
            bias = tl.minimum(tl.maximum(accepted - 1, 0), QUERY - 1)
            if COMMIT and selector == 2:
                # postprocess_mamba_fused_kernel may save a second state
                # at the last aligned prefix inside the accepted path.
                bs = tl.load(desc + 2)
                first = tl.load(seq_lens) - QUERY + 1
                boundary = ((first + bias) // bs) * bs - first
                if (boundary < 0) | (boundary == bias):
                    return
                bias = boundary
            index += bias
    else:
        index = row
        begin = 0
        length = SEGMENTS * STRIDE
    main = tl.load(sources + index).to(tl.int64)
    if main == 0:
        return
    private = (scratch_start + (branch - 1) * branch_stride + index).to(tl.int64)
    if COMMIT:
        src, dst = private, main
    else:
        src, dst = main, private

    # [segment, manager block, word]. Block-outer layouts use one segment,
    # layer-outer layouts split a block over multiple layers or heads.
    for start in range(tl.program_id(0) * BLOCK, length, tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        mask = i < length
        if SEGMENTS == 1:
            offset = begin + i
        else:
            offset = (i // STRIDE).to(tl.int64) * NUM_BLOCKS * STRIDE + i % STRIDE
        data = tl.load(pool + src * STRIDE + offset, mask=mask, other=0)
        tl.store(pool + dst * STRIDE + offset, data, mask=mask)


class TreeCache:
    """Fork a single request's writable pages and commit its winning branch."""

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        width: int,
        depth: int,
        kv_caches: list[torch.Tensor],
        draft_layer_names: set[str] | None = None,
    ):
        groups = kv_cache_config.kv_cache_groups
        reserved = kv_cache_config.tree_scratch_blocks
        self.num_blocks = kv_cache_config.num_blocks
        self.scratch_start = self.num_blocks - reserved
        if width < 2 or depth < 1 or self.scratch_start <= 1:
            raise ValueError(
                "Invalid DFlash2 tree dimensions or insufficient KV blocks"
            )
        self.width = width
        self.active_width = width
        self.query = depth + 1
        self.plan = []
        self.branch_stride = 0
        for gid, group in enumerate(groups):
            # A draft-only group owns different block IDs in the same pool.
            # If the group is mixed, copy its full page before drafting resumes.
            if not group.layer_names or (
                draft_layer_names and draft_layer_names.issuperset(group.layer_names)
            ):
                continue
            bs, span, mode = _group_plan(group, depth)
            self.plan.append((gid, bs, span, mode, self.branch_stride))
            self.branch_stride += span
        if not self.plan or not kv_caches:
            raise ValueError("DFlash2 tree verification requires a target KV cache")
        if self.branch_stride * (width - 1) > reserved:
            raise ValueError("DFlash2 worker needs more KV blocks than reserved")

        # Use the backing allocation, never individual aliases. This also covers
        # padding, QSA state and interleaved subpages inside a physical block.
        storage = kv_caches[0].untyped_storage()
        layouts = {(t.size, t.block_stride) for t in kv_cache_config.kv_cache_tensors}
        if len(layouts) != 1 or any(
            t.untyped_storage().data_ptr() != storage.data_ptr() for t in kv_caches
        ):
            raise ValueError(
                "DFlash2 trees require a shared, uniformly strided KV pool"
            )
        size, stride = layouts.pop()
        if (
            stride <= 0
            or size <= 0
            or storage.nbytes() < size
            or size % (self.num_blocks * stride)
        ):
            raise ValueError("Inconsistent DFlash2 KV allocation or block stride")
        self.segments = size // (self.num_blocks * stride)
        device = kv_caches[0].device
        raw = torch.empty(0, dtype=torch.uint8, device=device).set_(storage)
        self.pool = raw[:size].view(torch.int32) if stride % 4 == 0 else raw[:size]
        self.stride = stride // self.pool.element_size()
        self.regions: torch.Tensor | None = None
        self.seq_lens: torch.Tensor | None = None
        if self.segments == 1 and self.stride < 2**31:
            layers = {
                name: (t.offset + i * t.layer_stride, t.layer_stride)
                for t in kv_cache_config.kv_cache_tensors
                for i, name in enumerate(t.layers)
            }
            unit = self.pool.element_size()
            regions = []
            mamba_bytes = original_bytes = 0
            for gid, _, span, _, base in self.plan:
                group = groups[gid]
                compact = _compact_regions(
                    group, layers, base, span, self.query, stride, unit
                )
                if compact is None:
                    compact = [
                        _Region(base + i, 0, 0, 0, self.stride) for i in range(span)
                    ]
                regions.extend(compact)
                spec = group.kv_cache_spec
                if isinstance(spec, UniformTypeKVCacheSpecs):
                    spec = spec.first_spec
                if isinstance(spec, MambaSpec):
                    original_bytes += span * stride
                    mamba_bytes += unit * sum(
                        r.length for r in compact if r.selector != 2
                    )
            if mamba_bytes < original_bytes:
                regions.sort(key=lambda r: r.selector == 2)
                self.num_fork_regions = sum(r.selector != 2 for r in regions)
                self.regions = torch.tensor(regions, dtype=torch.int32, device=device)
                logger.info(
                    "DFlash2 tree Mamba state per extra path: %d bytes instead of "
                    "%d bytes per fork, plus aligned checkpoints on commit.",
                    mamba_bytes,
                    original_bytes,
                )
        self.sources = torch.empty(self.branch_stride, dtype=torch.int32, device=device)
        self.table_key: tuple[tuple[int, int, int], ...] = ()
        self.metadata: torch.Tensor
        self.table_block = triton.next_power_of_2(
            max(self.query, max(p[2] for p in self.plan))
        )

    def _copy(
        self,
        winner: torch.Tensor | None,
        counts: torch.Tensor | None,
        idx_mapping: torch.Tensor | None = None,
    ) -> None:
        regions = self.regions if counts is not None else None
        rows = self.branch_stride
        if regions is not None:
            rows = self.num_fork_regions if winner is None else regions.shape[0]
        tiles = min(128, cdiv(self.segments * self.stride, 1024))
        grid = (
            tiles,
            rows,
            self.active_width - 1 if winner is None else 1,
        )
        _copy_blocks_kernel[grid](
            self.pool,
            self.sources,
            winner,
            regions,
            counts,
            idx_mapping,
            self.seq_lens,
            self.scratch_start,
            self.branch_stride,
            QUERY=self.query,
            NUM_BLOCKS=self.num_blocks,
            STRIDE=self.stride,
            SEGMENTS=self.segments,
            WIDTH=self.active_width,
            COMMIT=winner is not None,
            BLOCK=1024,
        )

    def fork(
        self,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        seq_lens: torch.Tensor,
        width: int | None = None,
        *,
        num_accepted_tokens: torch.Tensor | None = None,
        idx_mapping: torch.Tensor | None = None,
    ) -> None:
        """After state preprocessing and row replication, before attention."""
        self.active_width = self.width if width is None else width
        assert 2 <= self.active_width <= self.width
        assert all(t.shape[0] >= self.active_width for t in block_tables)
        key = tuple((t.data_ptr(), t.stride(0), t.shape[1]) for t in block_tables)
        if key != self.table_key:
            assert len(block_tables) > self.plan[-1][0]
            for table in block_tables:
                assert table.dtype == torch.int32 and table.stride(1) == 1
                assert table.stride(0) >= table.shape[1]
            metadata = [(*key[p[0]], *p) for p in self.plan]
            self.metadata = torch.tensor(
                metadata, dtype=torch.int64, device="cpu", pin_memory=True
            ).to(self.pool.device, non_blocking=True)
            self.table_key = key
        assert slot_mappings.shape[1] >= self.active_width * self.query
        assert slot_mappings.shape[0] == len(block_tables)
        assert slot_mappings.stride(1) == 1
        _fork_tables_kernel[(len(self.plan), self.active_width - 1)](
            self.metadata,
            slot_mappings,
            seq_lens,
            self.sources,
            slot_mappings.stride(0),
            self.scratch_start,
            self.branch_stride,
            QUERY=self.query,
            BLOCK=self.table_block,
            num_warps=1,
        )
        self.seq_lens = seq_lens
        self._copy(
            None, num_accepted_tokens if idx_mapping is not None else None, idx_mapping
        )

    def commit(
        self, winner: torch.Tensor, num_sampled: torch.Tensor | None = None
    ) -> None:
        """Commit on device, before postprocessing state or proposing again."""
        self._copy(winner, num_sampled)
