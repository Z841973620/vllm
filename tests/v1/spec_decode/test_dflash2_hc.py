# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace as NS

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Qwen4 NVIDIA backend")
@pytest.mark.parametrize("mix", [False, True])
def test_qwen4_dflash2_layer_boundary(monkeypatch, mix):
    from vllm.models.qwen4_exp.nvidia import model as qwen

    monkeypatch.setattr(
        qwen, "get_pp_group", lambda: NS(is_first_rank=True, is_last_rank=True)
    )
    hf = NS(dflash_config={"target_layer_ids": [0, 1]})
    spec = NS(draft_model_config=NS(hf_config=hf))
    layers = get_eagle3_aux_layers_from_config(spec)
    assert layers == (1, 2)
    inputs = []

    class Mixer:
        def combine(self, hidden, output, injection):
            return hidden + output

        def mix(self, hidden):
            return hidden, hidden[:, :1] * 2, hidden

        def combine_and_mix(self, hidden, output, injection):
            return self.mix(self.combine(hidden, output, injection))

    class PLE:
        def start_prefetch(self, *args):
            pass

        def __call__(self, hidden, *args):
            return hidden + 10

    class Layer:
        __call__ = qwen.Qwen4ExpDecoderLayer.forward
        use_hc_sequence_parallel = use_sequence_parallel = False
        layer_type = "linear_attention"
        attn_hyper_connection = mlp_hyper_connection = Mixer()
        ple = None

        def linear_attn(self, hidden_states):
            inputs.append(hidden_states)
            return torch.ones_like(hidden_states)

        def mlp(self, hidden_states):
            return torch.ones_like(hidden_states)

    model = qwen.Qwen4ExpModel.__new__(qwen.Qwen4ExpModel)
    torch.nn.Module.__init__(model)
    model.config = NS(hc_count=2, num_hidden_layers=2)
    model._mtp_hidden_buffer = None
    model._use_hc_mix = mix
    model.use_hc_sequence_parallel = False
    if mix:
        for invalid in ((), (-1,), (2, 1), (1, 1), (1, 3)):
            with pytest.raises(ValueError, match="layer boundaries"):
                model._set_aux_hidden_state_layers(invalid)
    model._set_aux_hidden_state_layers(layers)
    model.layers = [Layer(), Layer()]
    model.layers[1].ple = PLE()
    model.start_layer, model.end_layer = 0, 2
    model.hyper_connection_mixer = Mixer()
    monkeypatch.setattr(model, "collect_remote_aux_hidden_states", lambda _: [])
    ids = torch.zeros(1, dtype=torch.long)
    out, taps = model(
        input_ids=ids,
        positions=ids,
        inputs_embeds=torch.ones(1, 1),
        query_start_loc=torch.tensor([0, 1]),
        ngram_context=ids,
    )
    # Pending HC combines add two per layer. PLE adds ten at entry to L1.
    assert out.item() == 30
    assert [t.item() for t in taps] == ([26, 30] if mix else [3, 15])
    if mix:
        assert taps[0] is inputs[1]
        assert taps[1] is out
