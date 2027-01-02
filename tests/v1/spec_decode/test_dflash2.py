# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model
from vllm.model_executor.models.qwen3_dflash2 import (
    DFlash2Qwen3ForCausalLM,
    _grouped_conv,
    _score_edges,
)
from vllm.model_executor.models.utils import map_draft_quant_config
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
    DFlash2Speculator,
    _build_draft_tree,
)


@pytest.mark.parametrize("complete", [False, True])
def test_fp16_dflash2_residual_scaling(complete):
    """Scale all branches together, including norm epsilon, or none of them."""
    eps = 1e-6
    layer = SimpleNamespace(
        input_layernorm=SimpleNamespace(variance_epsilon=eps),
        post_attention_layernorm=SimpleNamespace(variance_epsilon=eps),
    )
    draft = SimpleNamespace(
        model=SimpleNamespace(
            layers=[layer],
            input_embedding_scale=2.0,
            norm=SimpleNamespace(variance_epsilon=eps),
        ),
        config=SimpleNamespace(
            hidden_size=128,
            intermediate_size=256,
            rms_norm_eps=eps,
            dflash_config={"input_embedding_scale": 2.0},
        ),
    )
    weights = {}
    for name, k in (
        ("self_attn.o_proj", 128),
        ("mlp.down_proj", 256),
        ("mlp.up_proj", 128),
        ("mlp.gate_proj", 128),
    ):
        key = f"layers.0.{name}.weight"
        weights[key + "_packed"] = torch.zeros((8, k // 8), dtype=torch.int32)
        weights[key + "_scale"] = torch.ones((8, k // 32), dtype=torch.float16)
    if not complete:
        del weights["layers.0.mlp.down_proj.weight_packed"]
    DFlash2Qwen3ForCausalLM._rescale_packed_residual(draft, weights)
    factor = 1 / 256 if complete else 1.0
    assert draft.model.input_embedding_scale == 2 * factor
    assert weights["layers.0.self_attn.o_proj.weight_scale"].eq(factor).all()
    assert weights["layers.0.mlp.gate_proj.weight_scale"].eq(1).all()
    for proj in ("up", "down"):
        assert weights[f"layers.0.mlp.{proj}_proj.weight_scale"].eq(factor**0.5).all()
    for norm in (
        layer.input_layernorm,
        layer.post_attention_layernorm,
        draft.model.norm,
    ):
        assert norm.variance_epsilon == eps * factor**2


@pytest.mark.parametrize("block_size", [5, 8])
def test_grouped_conv_matches_reference(block_size: int):
    torch.manual_seed(0)
    batch, taps, num_groups, group_size = 3, 3, 4, 2
    hidden = torch.randn(batch * block_size, num_groups * group_size)
    delta = torch.randn(batch * block_size, taps, num_groups)
    base = torch.randn(taps, num_groups * group_size)

    actual = _grouped_conv(
        hidden, delta, base, block_size, num_groups, group_size, taps
    )
    hidden_blocks = hidden.view(batch, block_size, num_groups, group_size)
    expected = torch.zeros_like(hidden_blocks)
    base = base.view(taps, num_groups, group_size)
    delta = delta.view(batch, block_size, taps, num_groups)
    for position in range(block_size):
        for tap in range(min(taps, position + 1)):
            expected[:, position] += (
                base[tap] + delta[:, position, tap, :, None]
            ) * hidden_blocks[:, position - tap]

    torch.testing.assert_close(actual, expected.flatten(0, 1).flatten(-2))


@pytest.mark.skipif(not current_platform.is_cuda(), reason="This test requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "batch,num_groups,group_size,block_size,taps",
    [
        (7, 13, 11, 5, 1),
        (7, 13, 11, 5, 3),
        (7, 13, 11, 8, 2),
        (16, 64, 16, 8, 2),
        (16, 160, 16, 8, 2),
    ],
)
def test_grouped_conv_triton_matches_reference(
    dtype: torch.dtype,
    batch: int,
    num_groups: int,
    group_size: int,
    block_size: int,
    taps: int,
):
    torch.manual_seed(0)
    rows = batch * block_size
    hidden = torch.randn(rows, num_groups * group_size, device="cuda", dtype=dtype)
    base = torch.randn(taps, num_groups * group_size, device="cuda", dtype=dtype)
    projected = torch.randn(rows, 2, taps, num_groups, device="cuda", dtype=dtype)
    delta = projected[:, 1]

    actual = _grouped_conv(
        hidden, delta, base, block_size, num_groups, group_size, taps
    )

    hidden_blocks = hidden.float().view(batch, block_size, num_groups, group_size)
    expected = torch.zeros_like(hidden_blocks)
    base_blocks = base.float().view(taps, num_groups, group_size)
    delta_blocks = delta.float().view(batch, block_size, taps, num_groups)
    for position in range(block_size):
        for tap in range(min(taps, position + 1)):
            expected[:, position] += (
                base_blocks[tap] + delta_blocks[:, position, tap, :, None]
            ) * hidden_blocks[:, position - tap]

    torch.testing.assert_close(
        actual,
        expected.flatten(0, 1).flatten(-2).to(dtype),
        rtol=1e-2 if dtype is torch.bfloat16 else 1e-5,
        atol=1e-2 if dtype is torch.bfloat16 else 1e-5,
    )


def test_draft_quant_exclusions_include_global_layer_indices():
    quant_config = SimpleNamespace(
        exclude_modules=[
            "layers.0.mlp_conv*",
            "*layers.4.self_attn.q_proj",
            "layers.88.already_global",
            "lilicorr.layers.0.mlp.0",
        ]
    )

    map_draft_quant_config(quant_config, DFlashQwen3Model.hf_to_vllm_mapper, "", 88, 5)

    assert "layers.88.mlp_conv*" in quant_config.exclude_modules
    assert "*layers.92.self_attn.q_proj" in quant_config.exclude_modules
    assert quant_config.exclude_modules.count("layers.88.already_global") == 1
    assert "lilicorr.layers.88.mlp.0" not in quant_config.exclude_modules


def test_selector_edges_match_sequential_reference():
    torch.manual_seed(1)
    batch, steps, top_k, rank = 2, 4, 3, 5
    vocab = 17
    predecessors = torch.randn(vocab, rank)
    successors = torch.randn(vocab, rank)
    candidate_ids = torch.randint(vocab, (batch, steps, top_k))
    unary = torch.randn(batch, steps, top_k)
    hidden = torch.randn(batch, steps, rank)
    anchors = torch.randint(vocab, (batch,))

    actual = _score_edges(
        predecessors,
        successors,
        candidate_ids,
        unary,
        hidden,
        anchors,
        top_k,
    )
    expected = torch.empty_like(actual)
    for step in range(steps):
        pred = (
            anchors[:, None].expand(-1, top_k)
            if step == 0
            else candidate_ids[:, step - 1]
        )
        expected[:, step] = unary[:, step, None] + torch.einsum(
            "bpr,bcr->bpc",
            predecessors[pred] * hidden[:, step, None],
            successors[candidate_ids[:, step]],
        )

    torch.testing.assert_close(actual, expected)


def _stub_base(monkeypatch, draft_logits):
    """A DFlashSpeculator.__init__ that allocates only what the base class would.

    The real base class fills draft_logits from draft_logits_spec, so callers
    pass a tensor already in that state.
    """

    def init_base(self, _vllm_config, device):
        self.draft_model_config = SimpleNamespace(
            hf_config=SimpleNamespace(dflash_config={"selector_top_k": 3})
        )
        self.max_num_reqs = 2
        self.num_query_per_req = 5
        self.num_speculative_steps = 4
        self.vocab_size = 17
        self.draft_tokens = torch.empty((2, 4), dtype=torch.int64, device=device)
        self.draft_logits = draft_logits

    monkeypatch.setattr(DFlashSpeculator, "__init__", init_base)


def test_selector_leaves_greedy_drafting_without_proposal_logits(monkeypatch):
    """Greedy is the default, and it caches no proposal distribution.

    The base class allocates draft_logits only for "probabilistic"; verification
    reads `draft_logits is None` to decide whether a distribution is on offer, so
    allocating one here would claim a proposal the walk never sampled from.
    """
    _stub_base(monkeypatch, None)
    speculator = DFlash2Speculator(None, torch.device("cpu"))

    assert speculator.draft_logits is None
    assert speculator.tree_draft_tokens is None


def test_tree_draft_buffers(monkeypatch):
    _stub_base(monkeypatch, None)
    config = SimpleNamespace(speculative_config=SimpleNamespace(dflash2_tree_width=2))
    speculator = DFlash2Speculator(config, torch.device("cpu"))
    assert speculator.tree_draft_tokens is not None
    assert speculator.tree_draft_tokens.shape == (2, 2, 4)
    config.speculative_config.dflash2_tree_width = 4
    with pytest.raises(ValueError, match="selector_top_k"):
        DFlash2Speculator(config, torch.device("cpu"))


@pytest.mark.parametrize("steps", [1, 2, 7])
def test_draft_tree_ranks_new_prefixes(steps: int):
    """Compare against explicit enumeration of every greedy-suffix path."""
    batch, top_k, width = 3, 5, 4
    rng = torch.Generator().manual_seed(42)
    scores = torch.randn(batch, steps, top_k, top_k, generator=rng)
    ids = torch.arange(batch * steps * top_k).view(batch, steps, top_k) + 31
    walked = torch.empty(batch, steps, top_k)
    expected = torch.empty(batch, width, steps, dtype=torch.int64)
    for row in range(batch):
        alternatives = []
        for fork in [-1, *range(steps)]:
            for sibling in range(1 if fork == -1 else top_k):
                previous, probability, gain = 0, 1.0, 0.0
                path = []
                for step in range(steps):
                    edges = scores[row, step, previous]
                    if fork == -1:
                        walked[row, step] = edges
                    best = edges.argmax().item()
                    if step == fork and sibling == best:
                        break
                    previous = sibling if step == fork else best
                    path.append(ids[row, step, previous])
                    probability *= edges.softmax(0)[previous].item()
                    if step >= fork:
                        gain += probability
                else:
                    if fork == -1:
                        expected[row, 0] = torch.stack(path)
                    else:
                        alternatives.append((gain, torch.stack(path)))
        alternatives.sort(key=lambda pair: pair[0], reverse=True)
        expected[row, 1:] = torch.stack([p for _, p in alternatives[: width - 1]])

    out = torch.empty_like(expected)
    _build_draft_tree(ids, scores, walked, expected[:, 0], out)
    torch.testing.assert_close(out, expected)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="This test requires CUDA")
def test_draft_tree_graph_replay_uses_updated_edges():
    ids = torch.tensor([[[11, 12], [21, 22]]], device="cuda")
    scores = torch.tensor(
        [[[[2, 1], [2, 1]], [[5, 0], [0, 5]]]], dtype=torch.float32, device="cuda"
    )
    greedy = torch.tensor([[11, 21]], device="cuda")
    out = torch.empty((1, 2, 2), dtype=torch.int64, device="cuda")

    def run():
        _build_draft_tree(ids, scores, scores[:, :, 0], greedy, out)

    run()
    assert out.tolist() == [[[11, 21], [12, 22]]]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    scores[:, 0, :, 0].fill_(12)
    graph.replay()
    assert out.tolist() == [[[11, 21], [11, 22]]]


def test_selector_asks_for_fp32_proposal_logits():
    """The spec the base class allocates from: fp32, filled -inf.

    Not the head dtype -- rounding selector scores to bf16 moves the argmax of a
    candidate row often enough that the walk and the rejection sampler checking it
    would no longer read the same distribution.
    """
    dtype, fill = DFlash2Speculator.draft_logits_spec(None, None)

    assert dtype is torch.float32
    assert fill == float("-inf")


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("variant", ["dflash2", "lilicorr", "lilicorr_plain"])
def test_candidate_model_decoder_layer_cls(monkeypatch, variant):
    from types import SimpleNamespace

    from vllm.config import set_current_vllm_config
    from vllm.model_executor.models.lilicorr import LiLiCorr
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3DecoderLayer
    from vllm.model_executor.models.qwen3_dflash2 import (
        DFlash2Qwen3DecoderLayer,
        DFlash2Qwen3Model,
    )

    # 1. Mock get_current_vllm_config and TP groups
    mock_current_vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=16,
            user_specified_block_size=False,
            kv_cache_dtype_skip_layers=[],
            cache_dtype="auto",
            sliding_window=None,
            enable_prefix_caching=False,
        ),
        kv_transfer_config=None,
        speculative_config=None,
        attention_config=SimpleNamespace(
            use_non_causal=False,
            backend=None,
            backend_per_kind={},
        ),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(
            compile_custom_ops=False,
            custom_ops="all",
            enabled_custom_ops=set(),
            static_forward_context={},
            mode=0,  # CompilationMode.NONE is 0
        ),
        model_config=SimpleNamespace(
            dtype=torch.float32,
            is_mm_prefix_lm=False,
            rswa_window=None,
        ),
        kernel_config=SimpleNamespace(
            linear_backend="auto",
        ),
    )
    from vllm.platforms import current_platform

    monkeypatch.setattr(
        current_platform,
        "get_attn_backend_cls",
        lambda *args, **kwargs: (
            "vllm.v1.attention.backends.cpu_attn.CPUAttentionBackend"
        ),
    )

    class MockGroup:
        rank_in_group = 0
        world_size = 1

    monkeypatch.setattr(
        "vllm.distributed.parallel_state._TP",
        MockGroup(),
    )

    # 2. Mock vllm_config
    hf_config = SimpleNamespace(
        vocab_size=1000,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        rope_parameters={},
        intermediate_size=512,
        hidden_act="silu",
        dflash_config={
            "selector_rank": 4,
            "selector_top_k": 3,
            "conv_kernel_size": 0 if variant == "lilicorr_plain" else 3,
            "conv_group_size": 0 if variant == "lilicorr_plain" else 2,
            "block_size": 5,
            "lilicorr_candidate_topk": 4,
            "lilicorr_hidden_size": 8,
            "lilicorr_num_layers": 2,
            "lilicorr_num_heads": 2,
            "lilicorr_mlp_ratio": 2.0,
            "lilicorr_factor_dim": 4,
            "lilicorr_vector_eps": 1e-6,
            "lilicorr_logit_scale": 3.0,
            "use_aux_hidden_state": False,
        },
    )
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(
                hf_config=hf_config,
                quantization=None,
            ),
            num_speculative_tokens=4,
            enable_adaptive_verification=False,
        ),
        model_config=SimpleNamespace(
            dtype=torch.float32,
            is_mm_prefix_lm=False,
        ),
        load_config=SimpleNamespace(
            quantization=None,
            quantization_param_path=None,
        ),
    )
    mock_current_vllm_config.speculative_config = vllm_config.speculative_config
    vllm_config.compilation_config = mock_current_vllm_config.compilation_config

    # 3. Instantiate the model under meta device to avoid parameter allocation issues
    with set_current_vllm_config(mock_current_vllm_config), torch.device("meta"):
        model_cls = DFlash2Qwen3Model if variant == "dflash2" else LiLiCorr
        model = model_cls(vllm_config=vllm_config)

    # 4. Assert that the layers are DFlash2Qwen3DecoderLayer (the subclass)
    assert len(model.layers) == 2
    expected = (
        DFlashQwen3DecoderLayer
        if variant == "lilicorr_plain"
        else DFlash2Qwen3DecoderLayer
    )
    assert type(model.layers[0]) is expected


def test_conv_projections_use_draft_quant_config(monkeypatch):
    from torch import nn

    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.quantization import modelopt
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3DecoderLayer
    from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer
    from vllm.model_executor.models.utils import AutoWeightsLoader

    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(rank_in_group=0, world_size=1)
    )
    monkeypatch.setattr(
        DFlashQwen3DecoderLayer,
        "__init__",
        lambda self, *a, **kw: nn.Module.__init__(self),
    )
    # Exercise the real quantized parameter allocation without selecting a GPU kernel.
    monkeypatch.setattr(
        modelopt,
        "select_linear_kernel",
        lambda *a, **kw: SimpleNamespace(input_quant_key=lambda: None),
    )
    quant_config = modelopt.ModelOptNvFp4Config(
        quant_method="W4A16_NVFP4", is_checkpoint_nvfp4_serialized=True
    )
    layer = DFlash2Qwen3DecoderLayer(
        SimpleNamespace(
            speculative_config=SimpleNamespace(num_speculative_tokens=7),
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        ),
        config=SimpleNamespace(
            hidden_size=16,
            dflash_config={"conv_kernel_size": 2, "conv_group_size": 2},
        ),
        layer_idx=0,
        prefix="model.layers.0",
        quant_config=quant_config,
    )
    for name in ("attention_conv", "mlp_conv"):
        module = getattr(layer, name)
        projection = module.kernel_projection
        assert projection.weight.dtype == torch.uint8
        assert projection.weight.shape == (32, 8)
        weight = torch.ones_like(projection.weight)
        AutoWeightsLoader(module).load_weights([("kernel_projection.weight", weight)])
        torch.testing.assert_close(projection.weight, weight)
        assert module.base_kernel.dtype == torch.bfloat16


def test_context_kv_uses_quantized_projection_fallback(monkeypatch):
    from torch import nn

    from vllm.model_executor.models import qwen3_dflash

    class Projection(nn.Module):
        def __init__(self, packed_weight):
            super().__init__()
            self.register_buffer("packed_weight", packed_weight)
            self.quant_method = object()
            self.calls = 0

        def forward(self, hidden_states):
            self.calls += 1
            return torch.nn.functional.linear(hidden_states, self.packed_weight), None

    monkeypatch.setattr(
        qwen3_dflash.ops,
        "rms_norm",
        lambda output, hidden_states, weight, eps: output.copy_(hidden_states),
    )
    context_states = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    projections = [
        Projection(
            torch.tensor(
                [
                    [0.0, 0.0],
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [1.0, 1.0],
                    [1.0, -1.0],
                ]
            )
        ),
        Projection(
            torch.tensor(
                [
                    [0.0, 0.0],
                    [0.0, 0.0],
                    [2.0, 0.0],
                    [0.0, 2.0],
                    [-1.0, 0.0],
                    [0.0, -1.0],
                ]
            )
        ),
    ]
    model = SimpleNamespace(
        hidden_norm=SimpleNamespace(weight=nn.Parameter(torch.ones(2))),
        _rms_norm_eps=1e-6,
    )
    layers_attn = [
        SimpleNamespace(
            qkv_proj=projection,
            q_size=2,
            k_norm=SimpleNamespace(weight=nn.Parameter(torch.ones(2))),
        )
        for projection in projections
    ]
    qwen3_dflash.DFlashQwen3Model._build_context_kv_buffers(
        model,
        layers_attn,
        has_bias=False,
    )
    assert model._fused_kv_weight is None
    assert all(not hasattr(projection, "weight") for projection in projections)

    actual_k, actual_v = qwen3_dflash.DFlashQwen3Model._project_context_kv(
        model,
        context_states,
        num_ctx=2,
        num_layers=2,
        num_kv_heads=1,
        head_dim=2,
    )

    expected_k = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0]], [[2.0, 4.0], [6.0, 8.0]]]
    ).unsqueeze(2)
    expected_v = torch.tensor(
        [[[3.0, -1.0], [7.0, -1.0]], [[-1.0, -2.0], [-3.0, -4.0]]]
    ).unsqueeze(2)
    torch.testing.assert_close(actual_k, expected_k)
    torch.testing.assert_close(actual_v, expected_v)
    assert [projection.calls for projection in projections] == [1, 1]


def test_score_edges_keeps_out_of_vocabulary_anchors_in_range():
    """A request in chunked prefill anchors on its next prompt token, which can
    lie past the draft vocabulary (a multimodal placeholder)."""
    generator = torch.Generator().manual_seed(0)
    vocab_size, rank, top_k = 8, 4, 3
    predecessor_table = torch.randn(vocab_size, rank, generator=generator)
    successor_table = torch.randn(vocab_size, rank, generator=generator)
    candidate_ids = torch.randint(0, vocab_size, (2, 5, top_k), generator=generator)
    unary_logits = torch.randn(2, 5, top_k, generator=generator)
    hidden = torch.randn(2, 5, rank, generator=generator)

    def score(anchor_token_ids: list[int]) -> torch.Tensor:
        return _score_edges(
            predecessor_table,
            successor_table,
            candidate_ids,
            unary_logits,
            hidden,
            torch.tensor(anchor_token_ids),
            top_k,
        )

    torch.testing.assert_close(score([vocab_size, 2]), score([vocab_size - 1, 2]))


_EMBEDDING = "vllm.model_executor.layers.vocab_parallel_embedding"


def test_top_k_tokens_stay_in_the_processor_vocabulary(default_vllm_config):
    """A DFlash2 drafter takes candidates from the target's head, which can have
    rows past the draft vocabulary (a padded multimodal vocabulary). The
    candidates index the draft's codebooks, so top-k must not return those rows.
    """
    head_rows, vocab_size, hidden_size = 140, 128, 16
    # One vocabulary shard, so the reductions need no process group.
    with (
        mock.patch(f"{_EMBEDDING}.get_tensor_model_parallel_rank", return_value=0),
        mock.patch(
            f"{_EMBEDDING}.get_tensor_model_parallel_world_size", return_value=1
        ),
    ):
        head = ParallelLMHead(head_rows, hidden_size)
    with torch.no_grad():
        head.weight.zero_()
        head.weight[vocab_size:head_rows] = 1.0
    head.quant_method.process_weights_after_loading(head)
    hidden_states = torch.ones(4, hidden_size, dtype=head.weight.dtype)
    processor = LogitsProcessor(vocab_size)

    ids, _ = processor.get_top_k_tokens(head, hidden_states, 4)
    assert (ids < vocab_size).all()
    assert (processor.get_top_tokens(head, hidden_states) < vocab_size).all()
