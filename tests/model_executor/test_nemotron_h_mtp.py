# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch import nn


@pytest.mark.cpu_test
@pytest.mark.parametrize("global_experts", [None, 2], ids=["promoted-puzzle", "plain"])
def test_load_mtp_routed_experts(global_experts):
    from vllm.model_executor.models.nemotron_h import NemotronHMoE
    from vllm.model_executor.models.nemotron_h_mtp import NemotronHMTP

    model = object.__new__(NemotronHMTP)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(model_type="nemotron_h_mtp")
    if global_experts is None:
        model.config.mtp_n_routed_experts = 2
    else:
        model.config.n_routed_experts = global_experts
    model.has_own_lm_head = False
    mixer = NemotronHMoE.__new__(NemotronHMoE)
    nn.Module.__init__(mixer)
    mixer.n_routed_experts = 2
    mixer.n_redundant_experts = 0
    params = nn.ParameterDict(
        {
            name: nn.Parameter(torch.zeros(2), requires_grad=False)
            for name in ("w13_weight", "w2_weight", "w13_weight_scale")
        }
    )
    mixer.experts = nn.ModuleDict({"routed_experts": params})
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([nn.ModuleDict({"mixer": mixer})])

    def load(param, weight, name, *, expert_id, shard_id, return_success):
        assert return_success
        assert shard_id == ("w2" if name.endswith(".w2_weight") else "w1")
        param[expert_id].copy_(weight)
        return True

    for param in params.values():
        param.weight_loader = load
    loaded = model.load_weights(
        (
            f"language_model.mtp.layers.0.mixer.experts.{i}.{suffix}",
            torch.tensor(val),
        )
        for i in range(2)
        for suffix, val in (
            ("up_proj.weight", i + 1.0),
            ("down_proj.weight", i + 3.0),
            ("up_proj.weight_scale", i + 5.0),
        )
    )
    assert loaded == {
        f"model.layers.0.mixer.experts.routed_experts.{p}" for p in params
    }
    torch.testing.assert_close(params["w13_weight"], torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(params["w2_weight"], torch.tensor([3.0, 4.0]))
    torch.testing.assert_close(params["w13_weight_scale"], torch.tensor([5.0, 6.0]))
