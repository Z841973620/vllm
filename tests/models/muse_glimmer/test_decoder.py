# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.models.muse_glimmer import MuseGlimmerForCausalLM
from vllm.platforms import current_platform


@pytest.mark.cpu_test
def test_glimmer_qkv_gate_mapping_keeps_mlp_and_vision_shards():
    from vllm.models.muse_glimmer.common.model import _QKVG_MAPPER

    mapper = _QKVG_MAPPER | MuseGlimmerForCausalLM.hf_to_vllm_mapper
    targets = {
        "q_proj": 0,
        "k_proj": 1,
        "v_proj": 2,
        "gate_proj": 3,
        "output_gate_proj": 3,
    }
    for name, shard in targets.items():
        for suffix in ("weight", "weight_scale", "weight_scale_2"):
            key = f"model.language_model.layers.1.self_attn.{name}.{suffix}"
            [(mapped, weight)] = mapper.apply([(key, torch.empty(0))])
            assert mapped == f"model.layers.1.self_attn.qkv_proj.{suffix}"
            assert weight.shard_id == shard
    mlp = "model.layers.1.mlp.gate_proj.weight"
    vision = "model.vision_tower.layers.2.attn.q_proj.weight"
    [(m, gate), (v, q)] = mapper.apply(
        [(mlp, torch.empty(0)), (vision, torch.empty(0))]
    )
    assert m == "model.layers.1.mlp.gate_up_proj.weight" and gate.shard_id == 0
    assert (
        v == "vision_encoder.transformer.2.attn.qkv_proj.weight" and q.shard_id == "q"
    )


def _engine_config(tmp_path, architecture="MuseGlimmerForCausalLM"):
    from transformers import MuseGlimmerConfig

    from vllm.engine.arg_utils import EngineArgs

    MuseGlimmerConfig(
        architectures=[architecture], text_config={"num_hidden_layers": 2}
    ).save_pretrained(tmp_path)
    return EngineArgs(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        max_model_len=4096,
        dtype="bfloat16",
    ).create_engine_config()


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
@pytest.mark.parametrize(
    "architecture", ["MuseGlimmerForCausalLM", "MuseGlimmerForConditionalGeneration"]
)
def test_glimmer_graphs_without_compile(architecture, tmp_path, monkeypatch):
    """Both Glimmer aliases retain graph replay without compiling the model."""
    from vllm.config.compilation import CompilationMode, CUDAGraphMode
    from vllm.model_executor.models import ModelRegistry

    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    config = _engine_config(tmp_path, architecture)
    cls, _ = ModelRegistry.resolve_model_cls(architecture, config.model_config)
    assert cls is MuseGlimmerForCausalLM
    cc = config.compilation_config
    assert cc.mode == CompilationMode.NONE
    assert cc.use_breakable_cudagraph
    assert cc.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
def test_glimmer_output_gate_requires_matching_precision(tmp_path):
    from vllm.config import LoRAConfig
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptMixedPrecisionConfig,
    )
    from vllm.models.muse_glimmer.common.model import _can_pack_output_gate

    config = _engine_config(tmp_path)
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950

        if not on_gfx950():
            assert not _can_pack_output_gate(config, "model")
            return
    assert _can_pack_output_gate(config, "model")
    layers = {
        f"model.language_model.layers.{idx}.self_attn.{name}_proj": {
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
        }
        for idx in range(2)
        for name in ("q", "k", "v", "gate")
    }
    quant = ModelOptMixedPrecisionConfig.from_config(
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": None,
                "exclude_modules": [],
                "quantized_layers": layers,
            }
        }
    )
    assert isinstance(quant, ModelOptMixedPrecisionConfig)
    quant.apply_vllm_mapper(
        MuseGlimmerForCausalLM.hf_to_vllm_mapper.get_rename_mapper()
    )
    config.quant_config = quant
    assert _can_pack_output_gate(config, "model")
    gate = "model.layers.1.self_attn.output_gate_proj"
    quant.quantized_layers[gate]["quant_algo"] = "NVFP4"
    assert not _can_pack_output_gate(config, "model")
    del quant.quantized_layers[gate]
    assert not _can_pack_output_gate(config, "model")
    config.quant_config = None
    assert _can_pack_output_gate(config, "model")
    config.parallel_config.tensor_parallel_size = 2
    assert not _can_pack_output_gate(config, "model")
    config.parallel_config.tensor_parallel_size = 1
    config.lora_config = LoRAConfig()
    assert not _can_pack_output_gate(config, "model")


@pytest.mark.cpu_test
def test_packed_gate_rejects_inconsistent_weight_scales():
    from vllm.model_executor.layers.quantization.modelopt import WEIGHT, KNvfp4Static

    layer = torch.nn.Module()
    layer.prefix = "model.layers.0.self_attn.qkv_proj"
    layer.requires_shared_weight_global_scale = True
    layer.weight_scale = torch.ones(4, 1)
    layer.weight_scale_2 = torch.tensor([0.25, 0.25, 0.25, 0.5])
    scheme = KNvfp4Static()
    with pytest.raises(ValueError, match="different global weight scales"):
        scheme.process(layer, WEIGHT)
    layer.weight_scale_2.fill_(0.25)
    scheme.process(layer, WEIGHT)
    assert layer.weight_global_scale.item() == 0.25


@pytest.mark.cpu_test
def test_packed_gate_keeps_legacy_and_excluded_projections(monkeypatch):
    from types import SimpleNamespace

    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptMixedPrecisionConfig,
    )
    from vllm.models.muse_glimmer.common import model

    monkeypatch.setattr(
        model,
        "current_platform",
        SimpleNamespace(is_cuda=lambda: True, is_rocm=lambda: False),
    )
    text = SimpleNamespace(num_hidden_layers=1, use_attn_output_gate=False)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        model_config=SimpleNamespace(hf_config=text, dtype=torch.bfloat16),
        lora_config=None,
        quant_config=None,
    )
    assert not model._can_pack_output_gate(config, "model")
    text.use_attn_output_gate = True
    assert model._can_pack_output_gate(config, "model")

    prefix = "model.layers.0.self_attn."
    layers = {
        prefix + name: {"quant_algo": "W4A16_NVFP4", "group_size": 16}
        for name in model._QKVG_PROJS
    }
    quant = ModelOptMixedPrecisionConfig.from_config(
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": None,
                "exclude_modules": [],
                "quantized_layers": layers,
            }
        }
    )
    assert isinstance(quant, ModelOptMixedPrecisionConfig)
    config.quant_config = quant
    assert model._can_pack_output_gate(config, "model")
    for excluded in ("qkv_proj", "output_gate_proj"):
        quant.exclude_modules = [prefix + excluded]
        assert not model._can_pack_output_gate(config, "model")
    quant.exclude_modules = []
    quant.quantized_layers[prefix + "output_gate_proj"]["group_size"] = 32
    assert not model._can_pack_output_gate(config, "model")
