# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.config import SpeculativeConfig, VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_runner import BatchReqState, GPUModelRunner
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.dflash2.tree import DFlash2Tree
from vllm.v1.worker.gpu.spec_decode.dflash2.verification import _walk_tree


def _state():
    return BatchReqState(
        req_ids=["r"],
        num_scheduled_tokens=np.array([3], dtype=np.int32),
        num_tokens=3,
        num_draft_tokens_np=np.array([2], dtype=np.int32),
        idx_mapping_np=np.array([4], dtype=np.intp),
        prefill_len_np=np.array([10], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([10], dtype=np.int32),
        is_prefilling_np=np.array([False]),
        max_seq_len_np=None,
        has_prefill=False,
        prefill_runs_as_decode_np=None,
        decode_graph_eligible=True,
    )


def _sampler(monkeypatch):
    sampler = Sampler.__new__(Sampler)
    sampler.return_sampling_mask = False
    sampler.trace_replay_state = None
    monkeypatch.setattr(sampler, "get_logprobs_dims", Mock(return_value=None))
    return sampler


def test_tree_one_logical_request_and_winning_history(monkeypatch):
    # Previously 'r' was row 1 at slot 4. Now it is the only active request.
    proposals = torch.zeros((5, 3, 2), dtype=torch.int64)
    proposals[1] = torch.tensor([[1, 2], [1, 3], [4, 5]])
    cache = Mock()
    tree = DFlash2Tree(proposals, cache)
    state = _state()
    sampler = _sampler(monkeypatch)
    assert not tree.eligible(state, sampler, False)
    previous = InputBatch.make_dummy(2, 2, InputBuffers(5, 12, torch.device("cpu")))
    previous.req_ids = ["other", "r"]
    previous.idx_mapping_np = np.array([0, 4])
    previous.idx_mapping = torch.tensor([0, 4])
    tree.record(previous, 2)
    proposals.fill_(-1)
    assert tree.eligible(state, sampler, False)
    expanded = tree.expand(state)
    assert expanded.req_ids == ["r"] * 3
    assert expanded.num_tokens == 9
    assert expanded.idx_mapping_np.tolist() == [4] * 3
    assert expanded.num_draft_tokens_np is not None
    assert expanded.num_draft_tokens_np.tolist() == [2] * 3
    assert not tree.eligible(expanded, sampler, False)

    # Simulate prepare_inputs, including the end padding of a captured graph.
    batch = InputBatch.make_dummy(4, 12, InputBuffers(5, 12, torch.device("cpu")))
    batch.req_ids = expanded.req_ids
    batch.num_reqs, batch.num_tokens = 3, 9
    batch.num_draft_tokens = 6
    batch.idx_mapping_np = expanded.idx_mapping_np
    batch.idx_mapping = torch.from_numpy(batch.idx_mapping_np)
    batch.num_draft_tokens_per_req = expanded.num_draft_tokens_np
    batch.expanded_idx_mapping = torch.full((9,), 4)
    batch.expanded_local_pos = torch.arange(3).repeat(3)
    batch.input_ids[:9] = torch.tensor([7, 1, 2] * 3)
    batch.logits_indices = torch.arange(9)
    batch.cu_num_logits = torch.arange(0, 10, 3)
    batch.cu_num_logits_np = batch.cu_num_logits.numpy()
    logical = tree.prepare_paths(batch)
    assert batch.input_ids.tolist() == [7, 1, 2, 7, 1, 3, 7, 4, 5, 0, 0, 0]
    paths = batch.input_ids[:9].view(3, 3)
    draws = torch.tensor([[1, 3, 8], [1, 3, 9], [1, 0, 0]])
    tokens, count, winner = _walk_tree(paths, draws)
    rows = tree.commit(batch, logical, winner, count)
    assert winner.item() == 1
    cache.commit.assert_called_once_with(winner, count)
    assert rows.tolist() == [3, 4, 5]
    assert tokens.tolist() == [[1, 3, 9]] and count.item() == 3
    assert logical.input_ids.tolist() == [7, 1, 3]
    assert logical.req_ids == ["r"] and logical.idx_mapping.tolist() == [4]
    assert logical.num_reqs == logical.num_reqs_after_padding == 1
    assert logical.num_tokens == logical.num_tokens_after_padding == 3
    assert logical.num_draft_tokens == 2
    assert logical.query_start_loc.tolist() == logical.cu_num_logits.tolist() == [0, 3]
    assert logical.expanded_local_pos.tolist() == [0, 1, 2]
    assert logical.logits_indices.tolist() == [0, 1, 2]

    # Fallback must not expand stale proposals, trimmed steps or grammar rows.
    assert not tree.eligible(state._replace(req_ids=["recycled"]), sampler, False)
    assert not tree.eligible(state._replace(has_prefill=True), sampler, False)
    assert not tree.eligible(state._replace(num_tokens=2), sampler, False)
    assert not tree.eligible(state, sampler, True)
    sampler.get_logprobs_dims.return_value = (1, 0)
    assert not tree.eligible(state, sampler, False)
    tree.record(logical, 1)
    assert not tree.eligible(state, _sampler(monkeypatch), False)


def test_cost_decision_follows_live_request_and_shrinks_dispatch(monkeypatch):
    proposals = torch.zeros((5, 3, 2), dtype=torch.int64)
    widths = torch.tensor([3, 2, 1, 1, 1], dtype=torch.int32)
    tree = DFlash2Tree(proposals, Mock(), widths)
    state = _state()
    previous = InputBatch.make_dummy(2, 2, InputBuffers(5, 12, torch.device("cpu")))
    previous.req_ids = ["other", "r"]
    previous.idx_mapping_np = np.array([0, 4])
    previous.idx_mapping = torch.tensor([0, 4])
    tree.record(previous, 2)
    widths.fill_(1)  # next draft may overwrite the proposal buffer
    width = tree.choose_width("r")
    assert width == 2
    assert tree.expand(state, width).num_tokens == 6
    tree.record(previous, 2)
    assert tree.choose_width("r") == 1
    assert tree.width_counts == [1, 1, 0]
    tree.record(previous, 0)
    assert not tree.eligible(state, _sampler(monkeypatch), False)


@pytest.mark.parametrize("width,ready", [(1, False), (2, False), (3, True)])
def test_tree_dispatch_waits_only_after_staging(width, ready, monkeypatch):
    """A new width must never run a discarded forward or advance GDN twice."""
    state = _state()
    runner = Mock()
    runner._stage_dflash2_primary = GPUModelRunner._stage_dflash2_primary.__get__(
        runner
    )
    runner.dp_size = runner.dcp_size = 1
    runner.dp_rank = 0
    runner.lora_config = runner.pcp_manager = runner.ubatch_runner = None
    runner.aux_output_connector = None
    runner.is_encoder_decoder = runner.uses_inputs_embeds = False
    runner.observability_config.cudagraph_metrics = False
    runner.kv_cache_config.kv_cache_groups = []
    runner.gather_batch_req_state.return_value = (state, 3)
    runner.sampler = _sampler(monkeypatch)
    runner.model_state.prepare_inputs.return_value = {}
    runner.prepare_attn.return_value = ((), torch.empty(0))
    cache = Mock()
    tree = DFlash2Tree(torch.zeros(5, 3, 2), cache, torch.ones(5, dtype=torch.int32))
    runner.dflash2_tree = tree
    tree.last_requests = {"r": 4}
    tree.width_rows = {"r": 0}
    # Simulate an outstanding DMA. Reading this before the event would
    # either widen the wrong batch or use an invalid path count.
    tree.host_widths[0] = width if ready else -1
    event = Mock()
    tree.width_ready = event
    event.query.return_value = ready

    def finish_transfer():
        runner.model_state.prepare_attn.assert_called_once()
        runner.model_state.preprocess_state.assert_called_once()
        cache.fork.assert_not_called()
        tree.host_widths[0] = width

    event.synchronize.side_effect = finish_transfer
    runner.cudagraph_manager.dispatch.side_effect = lambda n, t, *a, **kw: (
        SimpleNamespace(
            num_reqs=n, num_tokens=t, cg_mode=CUDAGraphMode.FULL, num_ubatches=1
        )
    )

    def prepare(_output, req, desc, _loras):
        batch = InputBatch.make_dummy(
            desc.num_reqs, desc.num_tokens, InputBuffers(5, 12, torch.device("cpu"))
        )
        batch.req_ids = req.req_ids
        batch.idx_mapping_np = req.idx_mapping_np
        batch.num_draft_tokens_per_req = req.num_draft_tokens_np
        return batch

    runner.prepare_inputs.side_effect = prepare
    output = SimpleNamespace(
        total_num_scheduled_tokens=3,
        num_scheduled_tokens={"r": 3},
        has_structured_output_requests=False,
    )
    runner.cudagraph_manager.run_fullgraph.side_effect = StopIteration
    with pytest.raises(StopIteration):
        GPUModelRunner.execute_model(runner, output)
    runner.model_state.preprocess_state.assert_called_once()
    assert runner.prepare_inputs.call_count == 1 + int(not ready and width > 1)
    assert cache.fork.call_count == int(width > 1)
    assert tree.width_staged == int(width == 1 and not ready)
    assert event.synchronize.call_count == int(not ready)
    runner.cudagraph_manager.run_fullgraph.assert_called_once()
    assert runner.cudagraph_manager.run_fullgraph.call_args.args[0].num_reqs == width


def test_tree_scratch_is_worker_only():
    cfg = KVCacheConfig(
        num_blocks=100, kv_cache_tensors=[], kv_cache_groups=[], tree_scratch_blocks=26
    )
    scheduler = generate_scheduler_kv_cache_config([cfg])
    assert scheduler.num_blocks == 74 and scheduler.tree_scratch_blocks == 0
    assert cfg.num_blocks == 100 and cfg.tree_scratch_blocks == 26
    cfg.num_blocks = 27
    with pytest.raises(ValueError, match="No usable KV blocks"):
        generate_scheduler_kv_cache_config([cfg])


@pytest.mark.parametrize(
    "overrides,match",
    [
        (dict(method="eagle"), "DFlash2 draft model"),
        (dict(dflash2_tree_width=17), "selector_top_k"),
        (dict(rejection_sample_method="synthetic"), "standard"),
        (dict(draft_sample_method="probabilistic"), "greedy"),
        (dict(enable_adaptive_verification=True), "fixed depth"),
    ],
)
def test_tree_invalid_draft(overrides, match, monkeypatch):
    # Exercise the actual Pydantic validator without loading a checkpoint.
    monkeypatch.setattr(SpeculativeConfig, "__post_init__", lambda self: None)
    config = dict(
        tensor_parallel_size=None,
        num_speculative_tokens=2,
        dflash2_tree_width=2,
        method="dflash",
        draft_model_config=SimpleNamespace(
            architectures=["DFlash2DraftModel"],
            hf_config=SimpleNamespace(dflash_config={"selector_top_k": 16}),
        ),
        draft_sample_method="greedy",
        rejection_sample_method="standard",
        enable_adaptive_verification=False,
        num_speculative_tokens_per_batch_size=None,
        use_heterogeneous_vocab=False,
    )
    config.update(overrides)
    with pytest.raises(ValueError, match=match):
        SpeculativeConfig(**config)


def test_tree_runner_capacity():
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            dflash2_tree_width=2, num_speculative_tokens=2
        ),
        parallel_config=SimpleNamespace(
            world_size=1,
            data_parallel_size=1,
            use_ubatching=False,
            enable_batch_sharded_sampling=False,
        ),
        use_v2_model_runner=True,
        kv_transfer_config=None,
        lora_config=None,
        watermark_config=None,
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(
            use_replayssm=False, kv_sharing_fast_prefill=False
        ),
        aux_output_config=SimpleNamespace(enabled=False),
        model_config=SimpleNamespace(
            logits_processors=None,
            return_sampling_mask=False,
            enable_trace_replay=False,
            is_encoder_decoder=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=6),
    )
    VllmConfig._validate_dflash2_tree(config)
    config.scheduler_config.max_num_batched_tokens = 5
    with pytest.raises(ValueError, match="max_num_batched_tokens >= 6"):
        VllmConfig._validate_dflash2_tree(config)
    config.parallel_config.world_size = 2
    with pytest.raises(ValueError, match="single GPU"):
        VllmConfig._validate_dflash2_tree(config)
    config.speculative_config.dflash2_tree_width = 1
    VllmConfig._validate_dflash2_tree(config)
