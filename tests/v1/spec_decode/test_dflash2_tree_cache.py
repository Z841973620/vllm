# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_cache import (
    TreeCache,
    tree_scratch_blocks,
)


def _groups() -> list[KVCacheGroupSpec]:
    attn = dict(block_size=4, num_kv_heads=1, head_size=4, dtype=torch.float16)
    state = dict(shapes=((4,),), dtypes=(torch.float32,), num_speculative_blocks=3)
    return [
        KVCacheGroupSpec(
            ["attn"],
            UniformTypeKVCacheSpecs(
                block_size=4, kv_cache_specs={"attn": FullAttentionSpec(**attn)}
            ),
            interleaved_kernel_block_size=2,
        ),
        KVCacheGroupSpec(
            ["gdn"], MambaSpec(block_size=4, mamba_cache_mode="align", **state)
        ),
        KVCacheGroupSpec(["ple"], MambaSpec(block_size=32, **state)),
        KVCacheGroupSpec(["ring"], CircularBufferSpec(**attn)),
        KVCacheGroupSpec(["draft"], SlidingWindowSpec(**attn, sliding_window=8)),
    ]


def test_tree_reservation_covers_worst_case_alignment():
    groups = _groups()
    assert tree_scratch_blocks(groups, width=1, depth=3) == 0
    # At offset 3, four tokens span two blocks, six span three.
    assert tree_scratch_blocks(groups, 3, 3) == 2 * (2 + 4 + 4 + 1 + 2)
    assert tree_scratch_blocks([groups[0]], 2, 5) == 3
    with pytest.raises(ValueError, match="device KV groups"):
        tree_scratch_blocks(
            [KVCacheGroupSpec(["host"], groups[0].kv_cache_spec, host_resident=True)],
            2,
            3,
        )

    config = KVCacheConfig(
        num_blocks=48,
        kv_cache_groups=groups,
        kv_cache_tensors=[],
        tree_scratch_blocks=tree_scratch_blocks(groups[:-1], 3, 3),
    )
    with pytest.raises(ValueError, match="more KV blocks than reserved"):
        TreeCache(config, 3, 3, [torch.empty(1)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("segments,winner", [(1, 2), (3, 0), (3, 1)])
def test_tree_fork_and_commit_hybrid_cache(segments: int, winner: int):
    groups = _groups()
    width, depth, blocks = 3, 3, 48
    pool = torch.randint(256, (segments, blocks, 68), dtype=torch.uint8, device="cuda")
    config = KVCacheConfig(
        num_blocks=blocks,
        kv_cache_groups=groups,
        kv_cache_tensors=[
            KVCacheTensor(pool.numel(), ["attn"], blocks * 68, 68),
            KVCacheTensor(pool.numel(), ["gdn"], blocks * 68, 68),
        ],
        tree_scratch_blocks=tree_scratch_blocks(groups, width, depth),
    )
    cache = TreeCache(config, width, depth, [pool[..., 4:], pool], {"draft"})
    # First query at position 6, last at 9. The attention query crosses a
    # manager page. GDN has already advanced to its new aligned state window.
    rows = [[1, 2, 3, 0], [0, 0, 4, 5, 6, 7], [8, 9, 10, 11], [12], [0, 13, 14]]
    tables = tuple(
        torch.tensor(row, dtype=torch.int32, device="cuda").repeat(width + 1, 1)
        for row in rows
    )
    slots = torch.full((len(groups), 18), -1, dtype=torch.int64, device="cuda")
    slots[0, :4] = torch.arange(10, 14, device="cuda")
    slots[4, :4] = torch.arange(54, 58, device="cuda")
    seq_lens = torch.full((width,), 10, dtype=torch.int32, device="cuda")
    original = pool.clone()
    # A two-path decision must skip even the physical writes of path three,
    # regardless of graph padding or the configured maximum width.
    scratch = blocks - config.tree_scratch_blocks
    cache.fork(tables, slots[:, :8], seq_lens, width=2)
    assert tables[0][2].tolist() == rows[0]
    assert (slots[:, 8:] == -1).all()
    assert torch.equal(pool[:, scratch + 11 :], original[:, scratch + 11 :])
    cache.commit(torch.tensor(0, device="cuda"))
    cache.fork(tables, slots[:, :12], seq_lens)

    # Prefix blocks, the primary row, draft-only group and padding stay intact.
    for table, row in zip(tables, rows):
        assert table[0].tolist() == table[-1].tolist() == row
    assert tables[4].tolist() == [rows[4]] * (width + 1)
    assert slots[0, :4].tolist() == [10, 11, 12, 13]
    assert (slots[3] == -1).all()
    assert (slots[:, 12:] == -1).all()
    assert torch.equal(pool[:, :scratch], original[:, :scratch])
    for branch in (1, 2):
        base = scratch + (branch - 1) * 11
        assert tables[0][branch].tolist() == [1, base, base + 1, 0]
        assert tables[1][branch].tolist() == [0, 0] + list(range(base + 2, base + 6))
        assert tables[2][branch].tolist() == list(range(base + 6, base + 10))
        assert tables[3][branch].tolist() == [base + 10]
        assert slots[0, branch * 4 : (branch + 1) * 4].tolist() == list(
            range(4 * base + 2, 4 * base + 6)
        )
        assert torch.equal(pool[:, base : base + 11], original[:, 2:13])
        pool[:, base : base + 11].fill_(branch)
    pool[:, 2:13].zero_()
    cache.commit(torch.tensor(winner, device="cuda"))
    assert (pool[:, 2:13] == winner).all()
    assert torch.equal(pool[:, :2], original[:, :2])
    assert torch.equal(pool[:, 13:scratch], original[:, 13:scratch])

    # Re-use the plan on a one-page query with a null state slot. Previous
    # copy descriptors must not survive and block zero must never be written.
    for table in tables:
        table[1:width].copy_(table[:1])
    tables[1][:, -1].zero_()
    seq_lens.fill_(12)
    slots[0, :4] = torch.arange(12, 16, device="cuda")
    cache.fork(tables, slots[:, :12], seq_lens)
    assert tables[0][1].tolist() == [1, 2, scratch, 0]
    assert tables[1][1, -1] == 0
    previous = pool.clone()
    pool[:, scratch:].fill_(99)
    cache.commit(torch.tensor(1, device="cuda"))
    assert torch.equal(pool[:, :3], previous[:, :3])
    assert torch.equal(pool[:, 7], previous[:, 7])
    assert (pool[:, 3] == 99).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "mode,end,previous,sampled,live",
    [
        # Query positions 6..9, accepted through 8. Postprocessing must save
        # the state at position 7 for an aligned prefix hit.
        ("align", 10, 1, 3, (1, 2)),
        ("align", 12, 3, 4, (3,)),
        ("none", 10, 4, 3, (2,)),
    ],
)
def test_tree_copies_only_live_hybrid_state(mode, end, previous, sampled, live):
    state = dict(
        block_size=4,
        mamba_cache_mode=mode,
        num_speculative_blocks=3,
        page_size_padded=32,
    )
    gdn = MambaSpec(
        **state,
        shapes=((2,), (4,)),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    ple = MambaSpec(
        **state,
        shapes=((3,),),
        dtypes=(torch.float32,),
        mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
    )
    groups = [
        KVCacheGroupSpec(
            ["g0", "g1"],
            UniformTypeKVCacheSpecs(
                block_size=4,
                kv_cache_specs={"g0": gdn, "g1": gdn},
            ),
        ),
        KVCacheGroupSpec(["ple"], ple),
        _groups()[3],  # QSA raw ring uses 64 bytes of each physical block.
    ]
    width, depth, blocks = 3, 3, 32
    pool = torch.arange(blocks, dtype=torch.uint8, device="cuda")[:, None].repeat(1, 96)
    config = KVCacheConfig(
        num_blocks=blocks,
        kv_cache_groups=groups,
        kv_cache_tensors=[
            KVCacheTensor(pool.numel(), ["g0", "g1"], 32, 96),
            KVCacheTensor(pool.numel(), ["ple"], 32, 96),
            KVCacheTensor(pool.numel(), ["ring"], 64, 96),
        ],
        tree_scratch_blocks=tree_scratch_blocks(groups, width, depth),
    )
    cache = TreeCache(config, width, depth, [pool])
    prefix = [0, 0] if mode == "align" else []
    rows = [prefix + [1, 2, 3, 4], prefix + [5, 6, 7, 8], [9]]
    tables = tuple(
        torch.tensor(row, dtype=torch.int32, device="cuda").repeat(width, 1)
        for row in rows
    )
    slots = torch.full((3, width * (depth + 1)), -1, dtype=torch.int64, device="cuda")
    original = pool.clone()
    cache.fork(
        tables,
        slots,
        torch.full((width,), end, dtype=torch.int32, device="cuda"),
        num_accepted_tokens=torch.tensor(
            [2, previous], dtype=torch.int32, device="cuda"
        ),
        idx_mapping=torch.tensor([1], dtype=torch.int32, device="cuda"),
    )
    scratch = blocks - config.tree_scratch_blocks
    expected = original.clone()
    for branch in (0, 1):
        base = scratch + 9 * branch
        for start in (0, 32):
            expected[base, start : start + 8] = 1
            expected[base + previous - 1, start + 8 : start + 24] = previous
        expected[base + 4, :12] = 5
        expected[base + 8, :64] = 9
    assert torch.equal(pool, expected)

    # Poison inactive state and padding as well as the new branch outputs.
    pool[scratch : scratch + 9].fill_(100)
    pool[scratch + 9 :].fill_(200)
    cache.commit(
        torch.tensor(2, device="cuda"),
        torch.tensor([sampled], dtype=torch.int32, device="cuda"),
    )
    for start in (0, 32):
        expected[1, start : start + 8] = 200
        for slot in live:
            expected[1 + slot, start + 8 : start + 24] = 200
    expected[5, :12] = 200
    expected[9, :64] = 200
    assert torch.equal(pool[:scratch], expected[:scratch])
