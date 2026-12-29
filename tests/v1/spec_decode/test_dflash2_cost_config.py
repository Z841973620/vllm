# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.config import SpeculativeConfig


@pytest.fixture
def draft(monkeypatch):
    # Skip model loading but exercise the real config parser and validators.
    monkeypatch.setattr(SpeculativeConfig, "__post_init__", lambda self: None)
    return dict(
        method="dflash",
        num_speculative_tokens=3,
        draft_model_config=SimpleNamespace(
            architectures=["DFlash2DraftModel"],
            hf_config=SimpleNamespace(dflash_config={"selector_top_k": 16}),
            verify_with_parallel_config=lambda _: None,
            compute_hash=lambda: "draft",
        ),
    )


@pytest.mark.parametrize(
    "times",
    [[], [31], [31, 39, 44], [31, 0], [-1, 39], [31, float("nan")], [float("inf"), 39]],
)
def test_invalid_step_times(draft, times):
    with pytest.raises(ValueError, match="dflash2_tree_step_ms"):
        SpeculativeConfig(**draft, dflash2_tree_width=2, dflash2_tree_step_ms=times)


def test_single_path_lookahead_has_its_own_graph(draft):
    original = SpeculativeConfig(**draft)
    optimized = SpeculativeConfig(**draft, dflash2_tree_step_ms=[31])
    assert optimized.dflash2_tree_width == 1
    assert optimized.compute_hash() != original.compute_hash()


def test_dflash2_head_configs(draft):
    base = SpeculativeConfig(**draft)
    fp8 = SpeculativeConfig(**draft, dflash2_draft_head="fp8")
    nvfp4 = SpeculativeConfig(**draft, dflash2_draft_head="nvfp4")
    assert len({c.compute_hash() for c in (base, fp8, nvfp4)}) == 3
    SpeculativeConfig(
        **draft, dflash2_draft_head="nvfp4", draft_sample_method="probabilistic"
    )
    SpeculativeConfig(**draft, dflash2_draft_head="nvfp4", dflash2_tree_width=2)
    with pytest.raises(ValueError):
        SpeculativeConfig(**draft, dflash2_draft_head="invalid")


def test_head_rejects_a_different_drafter(draft):
    draft["draft_model_config"].architectures = ["LiLiCorrDraftModel"]
    with pytest.raises(ValueError, match="DFlash2 draft model"):
        SpeculativeConfig(**draft, dflash2_draft_head="nvfp4")


def test_dflash2_tap_metadata_override_and_graph_keys(draft):
    hf = draft["draft_model_config"].hf_config
    hf.dflash_config["target_layer_ids"] = [19, 23, 27, 31, 35]
    draft["target_model_config"] = SimpleNamespace(
        hf_text_config=SimpleNamespace(
            model_type="qwen4_exp_text", num_hidden_layers=40
        )
    )
    legacy = SpeculativeConfig(**draft)
    assert legacy.dflash2_aux_hidden_state is None
    old_key = legacy.compute_hash()
    hf.aux_hidden_state = "hc_mix"
    mixed = SpeculativeConfig(**draft)
    assert mixed.dflash2_aux_hidden_state == "hc_mix"
    SpeculativeConfig(
        **draft,
        dflash2_draft_head="nvfp4",
        dflash2_aux_hidden_state="hc_mix",
        draft_sample_method="probabilistic",
        rejection_sample_method="block",
    )
    mixed_key = mixed.compute_hash()
    assert mixed_key != old_key
    override = SpeculativeConfig(**draft, dflash2_aux_hidden_state="hc_mean")
    assert override.compute_hash() == old_key
    hf.dflash_config["target_layer_ids"] = [19, 23, 27, 31, 39]
    assert mixed_key != SpeculativeConfig(**draft).compute_hash()
    hf.aux_hidden_state = "other"
    with pytest.raises(ValueError, match="aux_hidden_state"):
        SpeculativeConfig(**draft)


def test_dflash2_tap_rejects_other_drafters(draft):
    draft["draft_model_config"].architectures = ["LiLiCorrDraftModel"]
    with pytest.raises(ValueError, match="DFlash2 draft model"):
        SpeculativeConfig(**draft, dflash2_aux_hidden_state="hc_mix")


def test_dflash2_temperature_scale(draft):
    with pytest.raises(ValueError, match="probabilistic"):
        SpeculativeConfig(**draft, draft_temperature_scale=0.6)
    draft.update(draft_sample_method="probabilistic", dflash2_draft_head="nvfp4")
    for invalid in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="draft_temperature_scale"):
            SpeculativeConfig(**draft, draft_temperature_scale=invalid)
    original = SpeculativeConfig(**draft)
    calibrated = SpeculativeConfig(**draft, draft_temperature_scale=0.6)
    assert original.compute_hash() != calibrated.compute_hash()


def test_step_times_distinguish_graphs_even_for_nonmonotonic_costs(draft):
    def graph_key(times):
        return SpeculativeConfig(
            **draft, dflash2_tree_width=3, dflash2_tree_step_ms=times
        ).compute_hash()

    assert len({graph_key(None), graph_key([31, 39, 38]), graph_key([31, 38, 39])}) == 3
