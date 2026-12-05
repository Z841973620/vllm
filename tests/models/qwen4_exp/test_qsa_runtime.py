# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dependency gates for the QSA backport; these checks do not run GPU kernels."""

import importlib
import importlib.metadata
from types import SimpleNamespace

import pytest

from vllm.models.qwen4_exp.nvidia.ops import qsa_flashinfer, qsa_nvfp4


@pytest.fixture(autouse=True)
def clear_flashinfer_feature_cache():
    qsa_flashinfer.has_flashinfer_qsa.cache_clear()
    yield
    qsa_flashinfer.has_flashinfer_qsa.cache_clear()


def test_bf16_fp8_qsa_does_not_require_new_flashinfer(monkeypatch):
    monkeypatch.setattr(qsa_flashinfer, "has_flashinfer", lambda: True)

    def missing_primts(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(qsa_flashinfer, "import_module", missing_primts)
    assert not qsa_flashinfer.has_flashinfer_qsa()


def test_nvfp4_rejects_old_flashinfer_before_cache_allocation(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.7.0+cu130")
    with pytest.raises(RuntimeError, match=r"0\.7\.6\.post1"):
        qsa_nvfp4.validate_qsa_nvfp4_runtime()


def test_nvfp4_rejects_incomplete_flashinfer_build(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.7.6.post1+cu130")
    monkeypatch.setattr(importlib, "import_module", lambda _: SimpleNamespace())
    with pytest.raises(RuntimeError, match="attention.prims_ts"):
        qsa_nvfp4.validate_qsa_nvfp4_runtime()


def test_nvfp4_accepts_matching_flashinfer_api(monkeypatch):
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "0.7.6.post1+cu130")
    primts = SimpleNamespace(
        QTokenKvBlockSparsePagedTSWrapper=object,
        get_q_token_kv_block_sparse_workspace_size=lambda: 0,
        q_token_kv_block_sparse_metadata=object(),
        decode=object(),
    )
    sparse = SimpleNamespace(qsa_sparse_paged_attention=lambda: None)
    modules = {"flashinfer.attention.prims_ts": primts, "flashinfer.sparse": sparse}
    monkeypatch.setattr(importlib, "import_module", modules.__getitem__)
    qsa_nvfp4.validate_qsa_nvfp4_runtime()
