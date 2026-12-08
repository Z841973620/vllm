# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from vllm.model_executor.model_loader.mtp_validation import (
    disable_mtp_completeness_check,
)
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    spec_decode_needs_target_embed,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

VOCAB, HIDDEN = 32, 8


@pytest.fixture
def qwen_shared_draft(monkeypatch):
    from vllm.config import CompilationMode
    from vllm.model_executor.layers import vocab_parallel_embedding as vocab
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.model_executor.models import qwen3_5_mtp as mtp
    from vllm.utils.torch_utils import set_default_torch_dtype

    monkeypatch.setattr(vocab, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(vocab, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(eagle_utils, "get_pp_group", _fake_pp(1))
    monkeypatch.setattr(mtp, "get_pp_group", _fake_pp(1))
    target = nn.Module()
    target.model = _inner(vocab.VocabParallelEmbedding(VOCAB, HIDDEN, torch.float16))
    target.lm_head = vocab.ParallelLMHead(VOCAB, HIDDEN, params_dtype=torch.float16)
    target.model.embed_tokens.weight.data.fill_(2)
    target.lm_head.weight.data.fill_(3)
    text = SimpleNamespace(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        num_hidden_layers=1,
        mtp_num_hidden_layers=1,
        tie_word_embeddings=False,
        rms_norm_eps=1e-5,
    )
    model_config = SimpleNamespace(
        hf_text_config=text,
        hf_config=SimpleNamespace(tie_word_embeddings=False),
        dtype=torch.float16,
        quantization=None,
        word_embeddings_untied_by_checkpoint=False,
        model_cls=mtp.Qwen3_5MTP,
    )
    config = SimpleNamespace(
        model_config=model_config,
        quant_config=None,
        load_config=SimpleNamespace(load_format="auto"),
        parallel_config=SimpleNamespace(tensor_parallel_size=4),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
    )
    config.speculative_config = SimpleNamespace(
        method="mtp",
        draft_model_config=model_config,
        draft_parallel_config=config.parallel_config,
        apply_draft_overrides=lambda cfg: cfg,
    )
    monkeypatch.setattr(
        eagle_utils, "get_draft_load_config", lambda cfg: cfg.load_config
    )
    monkeypatch.setattr(eagle_utils, "get_pp_safe_draft_load_config", lambda cfg: cfg)
    monkeypatch.setattr(eagle_utils, "get_model_cls", lambda cfg: cfg.model_cls)
    allocations = []

    def embedding(*args, **kwargs):
        allocations.append("embed")
        return vocab.VocabParallelEmbedding(*args, **kwargs)

    def head(*args, **kwargs):
        allocations.append("head")
        kwargs["quant_config"] = None
        return vocab.ParallelLMHead(*args, **kwargs)

    monkeypatch.setattr(mtp, "VocabParallelEmbedding", embedding)
    monkeypatch.setattr(mtp, "ParallelLMHead", head)
    monkeypatch.setattr(mtp, "ColumnParallelLinear", lambda a, b, **_: nn.Linear(a, b))
    monkeypatch.setattr(mtp, "Qwen3_5DecoderLayer", lambda *_, **__: nn.Linear(1, 1))
    monkeypatch.setattr(mtp, "Qwen3_5RMSNorm", lambda *_, **__: nn.Identity())
    monkeypatch.setattr(mtp, "LogitsProcessor", lambda *_: nn.Identity())
    monkeypatch.setattr(
        mtp, "is_model_fused_shared_expert_compatible", lambda *_: False
    )
    monkeypatch.setattr(mtp.Qwen3_5MoeMTP, "set_moe_parameters", lambda _: None)
    processed = Mock()
    monkeypatch.setattr(
        vocab.UnquantizedEmbeddingMethod,
        "process_weights_after_loading",
        lambda _, layer: processed(layer),
    )
    copied = Mock(wraps=vocab.copy_weight_)
    monkeypatch.setattr(vocab, "copy_weight_", copied)

    def construct():
        with set_default_torch_dtype(torch.float16):
            return model_config.model_cls(vllm_config=config)

    def load(*, vllm_config, model_config):
        draft = construct()
        assert isinstance(draft.model.embed_tokens, PPMissingLayer)
        assert isinstance(draft.lm_head, PPMissingLayer)
        draft.load_weights(
            [
                ("mtp.fc.weight", torch.ones(HIDDEN, HIDDEN * 2)),
                (
                    "model.language_model.embed_tokens.weight",
                    torch.zeros(VOCAB, HIDDEN),
                ),
                ("lm_head.weight", torch.zeros(VOCAB, HIDDEN)),
            ]
        )
        # Exercise the real post-load traversal while target modules stay outside it.
        process_weights_after_loading(draft, model_config, torch.device("cpu"))
        return draft

    monkeypatch.setattr(eagle_utils, "get_model", load)
    return SimpleNamespace(
        config=config,
        target=target,
        mtp=mtp,
        allocations=allocations,
        construct=construct,
        processed=processed,
        copied=copied,
    )


def _qwen_ct_config(ignore_head=True):
    from vllm.model_executor.layers.quantization.compressed_tensors import (
        compressed_tensors as ct,
    )

    return ct.CompressedTensorsConfig.from_config(
        {
            "format": "pack-quantized",
            "ignore": ["lm_head"] if ignore_head else [],
            "config_groups": {
                "group_0": {
                    "targets": ["lm_head"],
                    "format": "pack-quantized",
                    "weights": {
                        "num_bits": 4,
                        "type": "int",
                        "strategy": "group",
                        "group_size": 128,
                        "symmetric": True,
                        "dynamic": False,
                    },
                }
            },
        }
    )


@pytest.mark.parametrize("quantization", ["none", "auto_gptq", "compressed-tensors"])
@pytest.mark.parametrize(
    "model_type", ["qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"]
)
def test_qwen_mtp_defers_shared_allocations_until_target_attachment(
    qwen_shared_draft, model_type, quantization
):
    from transformers import PreTrainedConfig

    from vllm.config.speculative import SpeculativeConfig

    case = qwen_shared_draft
    if quantization == "compressed-tensors":
        case.config.quant_config = _qwen_ct_config()
    elif quantization == "auto_gptq":
        from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig

        case.config.quant_config = AutoGPTQConfig.from_config(
            {
                "bits": 4,
                "group_size": 128,
                "desc_act": False,
                "sym": True,
                "dynamic": {},
            }
        )
    alias = SpeculativeConfig.hf_config_override(
        PreTrainedConfig(
            model_type=model_type,
            architectures=["SomeArch"],
            mtp_num_hidden_layers=1,
        )
    )
    case.config.model_config.model_cls = getattr(case.mtp, alias.architectures[0])
    draft = eagle_utils.load_eagle_model(case.target, case.config)
    assert draft.model.embed_tokens is case.target.model.embed_tokens
    assert draft.lm_head is case.target.lm_head
    assert case.allocations == []
    case.copied.assert_not_called()
    case.processed.assert_not_called()
    assert (draft.model.fc.weight == 1).all()
    assert (draft.model.embed_tokens.weight == 2).all()
    assert (draft.lm_head.weight == 3).all()
    assert not hasattr(case.target.lm_head, "scheme")
    assert not isinstance(draft.model.embed_tokens, PPMissingLayer)
    assert not isinstance(draft.lm_head, PPMissingLayer)


@pytest.mark.parametrize(
    "mismatch",
    [
        "pp",
        "method",
        "class",
        "own_embed",
        "own_head",
        "dtype",
        "tp",
        "draft_tp",
        "vocab",
        "quantized_head",
        "quant_config",
        "ct_head",
        "missing_head",
        "meta",
        "loader",
    ],
)
def test_qwen_mtp_unsupported_sharing_keeps_normal_allocation(
    monkeypatch, qwen_shared_draft, mismatch
):
    case = qwen_shared_draft
    cfg, target = case.config, case.target
    if mismatch == "pp":
        monkeypatch.setattr(eagle_utils, "get_pp_group", _fake_pp(2))
    elif mismatch == "method":
        cfg.speculative_config.method = "eagle3"
    elif mismatch == "class":
        monkeypatch.setattr(eagle_utils, "get_model_cls", lambda _: nn.Module)
    elif mismatch in ("own_embed", "own_head"):
        flag = "has_own_embed_tokens" if mismatch == "own_embed" else "has_own_lm_head"
        monkeypatch.setattr(case.mtp.Qwen3_5MTP, flag, True, raising=False)
    elif mismatch == "dtype":
        target.lm_head.weight.data = target.lm_head.weight.float()
    elif mismatch == "tp":
        target.lm_head.tp_size = 2
    elif mismatch == "draft_tp":
        cfg.speculative_config.draft_parallel_config = SimpleNamespace(
            tensor_parallel_size=2
        )
    elif mismatch == "vocab":
        target.lm_head.num_embeddings += 1
    elif mismatch == "quantized_head":
        target.lm_head.quant_method = object()
    elif mismatch == "quant_config":
        cfg.quant_config = SimpleNamespace(get_name=lambda: "unsupported")
    elif mismatch == "ct_head":
        cfg.quant_config = _qwen_ct_config(ignore_head=False)
    elif mismatch == "missing_head":
        target.lm_head = PPMissingLayer()
    elif mismatch == "meta":
        target.lm_head.weight = nn.Parameter(
            torch.empty_like(target.lm_head.weight, device="meta")
        )
    elif mismatch == "loader":
        cfg.load_config.load_format = "sharded_state"
    with eagle_utils._qwen_mtp_shared_weight_scope(target, cfg):
        draft = case.construct()
    assert case.allocations == ["embed", "head"]
    assert not draft.is_unused_checkpoint_weight("lm_head.weight")
    assert not draft.is_unused_checkpoint_weight("model.embed_tokens.weight")
    assert not hasattr(target.lm_head, "scheme")


def test_qwen_mtp_load_failure_restores_standalone_construction(
    monkeypatch, qwen_shared_draft
):
    case = qwen_shared_draft

    def fail(**_):
        assert isinstance(case.construct().lm_head, PPMissingLayer)
        raise RuntimeError("injected draft load failure")

    monkeypatch.setattr(eagle_utils, "get_model", fail)
    with pytest.raises(RuntimeError, match="injected draft load failure"):
        eagle_utils.load_eagle_model(case.target, case.config)
    assert case.allocations == []
    standalone = case.construct()
    assert case.allocations == ["embed", "head"]
    assert not standalone.is_unused_checkpoint_weight("lm_head.weight")


def _fake_pp(world_size: int, is_last_rank: bool = True):
    return lambda: SimpleNamespace(
        world_size=world_size,
        is_last_rank=is_last_rank,
        is_first_rank=world_size == 1,
    )


def _inner(embed: nn.Module | None) -> nn.Module:
    inner = nn.Module()
    if embed is not None:
        inner.embed_tokens = embed
    return inner


def _embed(fill: float | None = None) -> nn.Embedding:
    embed = nn.Embedding(VOCAB, HIDDEN)
    if fill is not None:
        with torch.no_grad():
            embed.weight.fill_(fill)
    return embed


@pytest.mark.parametrize("draft_embed", ["loaded", "unset"])
def test_drafter_without_own_embedding_gets_the_targets(monkeypatch, draft_embed):
    monkeypatch.setattr(eagle_utils, "get_pp_group", _fake_pp(2))
    target_embed = _embed()
    draft_inner = _inner(_embed() if draft_embed == "loaded" else None)
    if draft_embed == "unset":
        draft_inner.embed_tokens = None
    draft = SimpleNamespace(has_own_embed_tokens=False)

    eagle_utils.maybe_share_target_embed(draft, draft_inner, _inner(target_embed))

    assert draft_inner.embed_tokens is target_embed


def test_missing_target_embedding_raises_instead_of_running_on_garbage(monkeypatch):
    monkeypatch.setattr(eagle_utils, "get_pp_group", _fake_pp(2))
    draft_inner = _inner(_embed())
    draft = SimpleNamespace(has_own_embed_tokens=False)

    with pytest.raises(RuntimeError, match="needs the target input embedding"):
        eagle_utils.maybe_share_target_embed(
            draft, draft_inner, _inner(PPMissingLayer())
        )


def test_drafter_with_distinct_weights_keeps_them(monkeypatch):
    monkeypatch.setattr(eagle_utils, "get_pp_group", _fake_pp(2))
    draft_embed = _embed(fill=1.0)
    draft_inner = _inner(draft_embed)
    draft = SimpleNamespace(has_own_embed_tokens=True)

    eagle_utils.maybe_share_target_embed(draft, draft_inner, _inner(_embed(fill=2.0)))

    assert draft_inner.embed_tokens is draft_embed


def test_mtp_style_drafter_is_left_alone_under_pp(monkeypatch):
    monkeypatch.setattr(eagle_utils, "get_pp_group", _fake_pp(2))
    draft_embed = _embed()
    draft_inner = _inner(draft_embed)

    eagle_utils.maybe_share_target_embed(nn.Module(), draft_inner, _inner(_embed()))

    assert draft_inner.embed_tokens is draft_embed


@pytest.mark.parametrize(
    "method,pp_size,is_last_rank,expected",
    [
        ("eagle", 2, True, True),
        ("eagle3", 2, True, True),
        ("dflash", 2, True, True),
        ("dspark", 2, True, True),
        ("eagle3", 1, True, False),
        ("eagle3", 2, False, False),
        ("mtp", 2, True, False),
        (None, 2, True, False),
    ],
)
def test_target_embedding_provisioning(
    monkeypatch, method, pp_size, is_last_rank, expected
):
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pp_group",
        _fake_pp(pp_size, is_last_rank),
        raising=True,
    )
    speculative_config = None if method is None else SimpleNamespace(method=method)
    config = SimpleNamespace(speculative_config=speculative_config)
    assert spec_decode_needs_target_embed(config) is expected


@pytest.mark.parametrize(
    "pp_size,is_last_rank,expected",
    [(2, True, True), (2, False, False), (1, True, False)],
)
def test_mtp_target_embedding_requires_model_opt_in(
    monkeypatch, pp_size, is_last_rank, expected
):
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pp_group",
        _fake_pp(pp_size, is_last_rank),
    )
    config = SimpleNamespace(speculative_config=SimpleNamespace(method="mtp"))
    assert spec_decode_needs_target_embed(config, include_mtp=True) is expected
    assert not spec_decode_needs_target_embed(config)


@pytest.fixture
def m3_modules():
    if not current_platform.is_cuda_alike():
        pytest.skip("M3 model imports require CUDA or ROCm dependencies")
    backend = "amd" if current_platform.is_rocm() else "nvidia"
    root = f"vllm.models.minimax_m3.{backend}"
    return importlib.import_module(f"{root}.mtp"), importlib.import_module(
        f"{root}.model"
    )


@pytest.fixture
def m3_config():
    hf_config = SimpleNamespace(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        num_local_experts=0,
        num_hidden_layers=0,
        rms_norm_eps=1e-5,
    )
    return SimpleNamespace(
        use_v2_model_runner=True,
        load_config=SimpleNamespace(load_format="auto"),
        model_config=SimpleNamespace(hf_text_config=hf_config),
        speculative_config=SimpleNamespace(
            method="mtp", draft_model_config=SimpleNamespace(hf_config=hf_config)
        ),
        quant_config=None,
        cache_config=None,
    )


@pytest.fixture
def make_m3_draft(monkeypatch, m3_modules, m3_config):
    mtp, _ = m3_modules
    inner = _inner(_embed())
    inner.layers = nn.ModuleDict({"0": nn.Linear(1, 1, bias=False)})
    inner.num_mtp_layers = 1
    monkeypatch.setattr(mtp, "MiniMaxM3MultiTokenPredictor", lambda **_: inner)
    monkeypatch.setattr(mtp, "ParallelLMHead", lambda *_, **kw: _embed())
    monkeypatch.setattr(mtp, "LogitsProcessor", lambda *_: None)
    monkeypatch.setattr(
        mtp, "fused_moe_make_expert_params_mapping", lambda *_, **kw: []
    )
    monkeypatch.setattr(mtp, "get_pp_group", _fake_pp(2))
    monkeypatch.setattr(eagle_utils, "get_pp_group", _fake_pp(2))
    return lambda: mtp.MiniMaxM3MTP(vllm_config=m3_config)


@pytest.mark.parametrize(
    "key",
    [None, "model.embed_tokens.weight", "language_model.model.embed_tokens.weight"],
)
def test_m3_checkpoint_embedding_ownership(make_m3_draft, key):
    """Actual M3 loading determines sharing and survives an unrelated reload."""
    draft = make_m3_draft()
    assert draft.has_own_embed_tokens
    weights = [("model.mtp.layers.0.weight", torch.ones(1, 1))]
    if key is not None:
        weights.append((key, torch.ones(VOCAB, HIDDEN)))
    loaded = draft.load_weights(weights)
    assert ("model.embed_tokens.weight" in loaded) is (key is not None)
    with disable_mtp_completeness_check():
        draft.load_weights([("lm_head.weight", torch.zeros(VOCAB, HIDDEN))])
    assert draft.has_own_embed_tokens is (key is not None)
    target = _inner(_embed(fill=2.0))
    original = draft.model.embed_tokens
    eagle_utils.maybe_share_target_embed(draft, draft.model, target)
    if key is None:
        assert draft.model.embed_tokens is target.embed_tokens
    else:
        assert draft.model.embed_tokens is original
        torch.testing.assert_close(original.weight, torch.ones(VOCAB, HIDDEN))


@pytest.mark.parametrize(
    "load_format", ["dummy", "sharded_state", "runai_streamer_sharded", "tensorizer"]
)
def test_m3_direct_loader_embedding_ownership(make_m3_draft, m3_config, load_format):
    """Directly loaded embeddings survive transfers and share only when equal."""
    m3_config.load_config.load_format = load_format
    draft = make_m3_draft()
    draft.load_state_dict(
        {key: torch.ones_like(value) for key, value in draft.state_dict().items()}
    )
    with disable_mtp_completeness_check():
        draft.load_weights([("model.mtp.layers.0.weight", torch.zeros(1, 1))])
    target = _inner(_embed(fill=2.0))
    original = draft.model.embed_tokens
    eagle_utils.maybe_share_target_embed(draft, draft.model, target)
    assert draft.model.embed_tokens is (
        target.embed_tokens if load_format == "dummy" else original
    )
    if load_format != "dummy":
        equal_target = _inner(_embed(fill=1.0))
        eagle_utils.maybe_share_target_embed(draft, draft.model, equal_target)
        assert draft.model.embed_tokens is equal_target.embed_tokens


@pytest.mark.parametrize("use_v2,pp_size", [(True, 1), (False, 1), (False, 2)])
def test_m3_preserves_legacy_embedding_sharing(
    monkeypatch, m3_modules, m3_config, make_m3_draft, use_v2, pp_size
):
    mtp, _ = m3_modules
    m3_config.use_v2_model_runner = use_v2
    monkeypatch.setattr(mtp, "get_pp_group", _fake_pp(pp_size))
    draft = make_m3_draft()
    draft.load_weights(
        [
            ("model.mtp.layers.0.weight", torch.ones(1, 1)),
            ("model.embed_tokens.weight", torch.ones(VOCAB, HIDDEN)),
        ]
    )
    assert not hasattr(draft, "has_own_embed_tokens")


@pytest.mark.parametrize(
    "rank,use_v2,method,expected",
    [
        (0, True, "mtp", True),
        (1, True, "mtp", False),
        (2, True, "mtp", True),
        (2, False, "mtp", False),
        (2, True, None, False),
    ],
)
def test_m3_target_allocates_embedding_on_required_stage(
    monkeypatch, m3_modules, m3_config, rank, use_v2, method, expected
):
    _, model = m3_modules
    pp = lambda: SimpleNamespace(
        world_size=3, is_first_rank=rank == 0, is_last_rank=rank == 2
    )
    monkeypatch.setattr(model, "get_pp_group", pp)
    monkeypatch.setattr("vllm.distributed.parallel_state.get_pp_group", pp)
    monkeypatch.setattr(model, "VocabParallelEmbedding", lambda *_, **kw: _embed())
    monkeypatch.setattr(model, "make_layers", lambda *_, **kw: (0, 0, nn.ModuleList()))
    monkeypatch.setattr(model, "MiniMAXGemmaRMSNorm", lambda *_, **kw: nn.Identity())
    m3_config.use_v2_model_runner = use_v2
    if method is None:
        m3_config.speculative_config = None
    target = model.MiniMaxM3Model(vllm_config=m3_config)
    assert isinstance(target.embed_tokens, nn.Embedding) is expected


@pytest.mark.parametrize("initial_embed", [False, True])
def test_m3_weight_transfer_updates_embedding_ownership(make_m3_draft, initial_embed):
    """Layer transfers retain ownership; newly loaded embeddings become owned."""
    draft = make_m3_draft()
    weights = [("model.mtp.layers.0.weight", torch.ones(1, 1))]
    if initial_embed:
        weights.append(("model.embed_tokens.weight", torch.ones(VOCAB, HIDDEN)))
    draft.load_weights(weights)
    with disable_mtp_completeness_check():
        draft.load_weights([("model.mtp.layers.0.weight", torch.zeros(1, 1))])
        assert draft.has_own_embed_tokens is initial_embed
        draft.load_weights(
            [("model.embed_tokens.weight", torch.full((VOCAB, HIDDEN), 3.0))]
        )
    assert draft.has_own_embed_tokens
    target = _inner(_embed(fill=2.0))
    original = draft.model.embed_tokens
    eagle_utils.maybe_share_target_embed(draft, draft.model, target)
    assert draft.model.embed_tokens is original
    torch.testing.assert_close(original.weight, torch.full((VOCAB, HIDDEN), 3.0))
