# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.kernels.utils import opcheck
from vllm import _custom_ops as ops  # noqa: F401


def test_gptq_shuffle_opcheck():
    weight = torch.randint(
        -2000000, 2000000, (1792, 4096), device="cuda", dtype=torch.int32
    )
    bit = 4
    opcheck(torch.ops._C.gptq_shuffle, (weight, bit))


def test_gptq_gemm_opcheck():
    a = torch.rand((240, 4096), device="cuda", dtype=torch.float16)
    weight = torch.randint(
        -2000000, 2000000, (512, 6144), device="cuda", dtype=torch.int32
    )
    zeros = torch.zeros((32, 768), device="cuda", dtype=torch.int32)
    scales = torch.rand((32, 6144), device="cuda", dtype=torch.float16)
    use_exllama = True
    bit = 4
    # Test both GPTQv1 and GPTQv2 format
    opcheck(torch.ops._C.gptq_gemm, (a, weight, zeros, scales, use_exllama, True, bit))
    opcheck(torch.ops._C.gptq_gemm, (a, weight, zeros, scales, use_exllama, False, bit))


@pytest.mark.parametrize(
    "m,k,n", [(4, 4352, 4096), (8, 4352, 4096), (16, 4352, 4096), (4, 1536, 5120)]
)
@pytest.mark.parametrize("v2", [False, True])
def test_pascal_gptq_grouped_matmul(m, k, n, v2):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (6, 0):
        pytest.skip("requires GP100")

    rng = torch.Generator().manual_seed(73)
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)
    raw = torch.randint(
        -(2**31), 2**31 - 1, (k // 8, n), dtype=torch.int32, generator=rng
    )
    zeros = torch.randint(0, 15, (k // 128, n), dtype=torch.int32, generator=rng)
    scales = (torch.randint(1, 16, zeros.shape, generator=rng).float() / 1024).half()
    zero_offset = int(not v2)
    zeros[:, :3] = 8 - zero_offset
    scales[:, :3] = 1
    # At the FP16 maximum, use zero coefficients at that position so every
    # checked dot remains representable even before its group scale.
    group_zero = zeros[0] + zero_offset
    neutral = (group_zero[:, None] << shifts).sum(-1, dtype=torch.int32)
    raw[:16] = neutral
    raw[:, :2] = -2004318072  # 0x88888888
    raw[:, 2] = -1717986919  # 0x99999999, unit weights
    raw[0, 0] += 1 << 4
    raw[1:5, 1] = -1717986919  # Sixteen positive and sixteen negative large products.

    x = torch.randn((m, k), generator=rng).half()
    x[:3].zero_()
    x[1, 0], x[1, 1] = 65504, 2**-20
    x[1, 8:24], x[1, 24:40] = 8192, -8192
    x[2, -1] = 1
    sample = torch.arange(32)
    codes = ((raw[:, sample].T[:, :, None] >> shifts) & 15).flatten(1)
    weights = codes - (zeros[:, sample].T + zero_offset).repeat_interleave(128, 1)
    weights = weights.float() * scales[:, sample].T.float().repeat_interleave(128, 1)
    ref = x.float() @ weights.T

    packed = raw.cuda()
    ops.gptq_shuffle(packed, 4)
    packed_zeros = (zeros.view(k // 128, n // 8, 8) << shifts).sum(
        -1, dtype=torch.int32
    )
    out = (
        ops.gptq_gemm(x.cuda(), packed, packed_zeros.cuda(), scales.cuda(), True, v2, 4)
        .cpu()
        .float()
    )
    assert out[0].count_nonzero() == 0
    assert out[1, 0] == 2**-20
    assert out[1, 1] == 0
    torch.testing.assert_close(out[2, sample], ref[2].half().float(), rtol=0, atol=0)
    for row, expected in zip(out[3:, 3:32], ref[3:, 3:]):
        assert (row - expected).norm() < 0.003 * expected.norm()

    # The unit-weight column sums signed partials in FP16 atomics. Opposite
    # partials can nearly cancel, so bound absolute error by their magnitudes.
    unit_roundoff = torch.finfo(torch.float16).eps / 2
    group_sums = x.float().view(m, k // 128, 128).sum(-1)
    error_bound = unit_roundoff * (
        (k // 128 + 1) * group_sums.abs().sum(-1) + 8 * x.float().abs().sum(-1)
    )
    assert ((out[:, 2] - ref[:, 2]).abs() <= error_bound).all()

    # Preserve small residuals when larger terms cancel across packed words.
    cancel = torch.zeros_like(x, device="cuda")
    cancel[:, 0], cancel[:, 8], cancel[:, 16] = 128, 2**-10, -128
    residual = ops.gptq_gemm(
        cancel, packed, packed_zeros.cuda(), scales.cuda(), True, v2, 4
    )
    assert (residual[:, 2] == 2**-10).all()

    if k == 1536:
        device_zeros, device_scales = packed_zeros.cuda(), scales.cuda()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = ops.gptq_gemm(
                cancel, packed, device_zeros, device_scales, True, v2, 4
            )
        cancel.zero_()
        graph.replay()
        assert replayed.count_nonzero() == 0
        cancel[:, -1] = 1
        graph.replay()
        torch.testing.assert_close(
            replayed.cpu()[:, sample],
            weights[:, -1].half().expand(m, -1),
            rtol=0,
            atol=0,
        )

        # A contiguous slice may start between 16-byte vector boundaries.
        # Offset each vector input separately to cover both fallback paths.
        for offset_activation in (True, False):
            original = cancel if offset_activation else packed
            offset = torch.empty(
                original.numel() + 1, dtype=original.dtype, device=original.device
            )[1:].view_as(original)
            offset.copy_(original)
            assert offset.is_contiguous() and offset.data_ptr() % 16 != 0
            x_view = offset if offset_activation else cancel
            w_view = packed if offset_activation else offset
            actual = ops.gptq_gemm(
                x_view, w_view, device_zeros, device_scales, True, v2, 4
            )
            torch.testing.assert_close(actual, replayed, rtol=0, atol=0)

            offset_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(offset_graph):
                captured = ops.gptq_gemm(
                    x_view, w_view, device_zeros, device_scales, True, v2, 4
                )
            offset.zero_()
            offset_graph.replay()
            if offset_activation:
                assert captured.count_nonzero() == 0
            else:
                # The last input is one, column 2 has zero-point 8 and scale 1.
                # Replay must refresh its aligned clone from the changed weights.
                assert (captured[:, 2] == -8).all()
