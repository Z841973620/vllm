# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the gfx1100 HC dispatch boundaries against the eager equations."""

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="Requires the ROCm HC kernels"
)


@pytest.mark.usefixtures("dist_init", "default_vllm_config")
@pytest.mark.parametrize("hidden,rank", [(2560, 320), (2048, 256)])
@pytest.mark.parametrize("rows", [1, 2, 3, 16, 17, 32, 33])
@pytest.mark.parametrize("per_branch", [False, True])
@pytest.mark.parametrize("padded", [False, True])
@torch.inference_mode()
def test_hc_rdna3_combine_and_mix(hidden, rank, rows, per_branch, padded):
    from vllm.models.qwen4_exp.amd.hyperconnection import (
        GatedResidual,
        HyperConnectionConfig,
        _hc_rdna3_supported,
    )

    hc, eps = 4, 1e-6
    if not _hc_rdna3_supported(hc, hidden, rank):
        pytest.skip("gfx1100 HC kernels unavailable")
    width = hidden * hc
    gen = torch.Generator(device="cuda").manual_seed(17)

    def randn(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.float16, generator=gen)

    h = randn(rows, width)
    x = randn(rows, hidden)
    inj = randn(rows, 16)[:, :hc]
    norm = randn(width if per_branch else hidden)
    down = randn(rank + 16, width + 64 * padded) / width**0.5
    down = down[:, :width]
    up = randn(width, rank) / rank**0.5
    # The merged projection can have a padded row stride on RDNA.
    with torch.device("cuda"):
        module = GatedResidual(
            HyperConnectionConfig(
                hc_count=hc,
                hidden_size=hidden,
                params_dtype=torch.float16,
                hc_lowrank=rank,
                rms_norm_eps=eps,
                hc_per_branch_norm=per_branch,
            )
        )
    assert module.hc_rdna3
    module.hc_norm.weight.data = norm
    module.input_mix_weight_down_block_inject.weight.data = down
    module.input_mix_weight_up.weight.data = up
    actual = module.combine_and_mix(h, x, inj)

    coeff = 2 * torch.sigmoid(inj.float() / hc)
    residual = (h.float().view(rows, hc, hidden) + coeff[..., None] * x[:, None]).half()
    xn = F.rms_norm(residual.float(), (hidden,), eps=eps)
    xn = (xn * (1 + norm.float().view(-1, hidden))).half().flatten(1)
    dl = F.linear(xn.float(), down.float()).half()
    lowrank = F.silu(dl[:, :rank].float() / hc).half()
    gate = F.linear(lowrank.float(), up.float()).half()
    mixed = (gate.float().sigmoid() * xn).view(rows, hc, hidden).mean(1)
    expected = (residual.flatten(1), mixed.half(), dl[:, rank : rank + hc])
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=3e-2, rtol=2e-2)
