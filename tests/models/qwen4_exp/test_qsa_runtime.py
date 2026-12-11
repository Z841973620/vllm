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


def _cake_jit(arches):
    """The registry of a FlashInfer Cake package that exports ``arches``."""

    def arch_for_capability(capability):
        arch = f"sm_{capability[0]}{capability[1]}a"
        return arch if arch in arches else None

    return SimpleNamespace(arch_for_capability=arch_for_capability)


@pytest.mark.parametrize(
    "capability, arches, backend",
    [
        ((8, 0), (), "default"),
        ((8, 6), (), "default"),
        ((8, 7), (), "default"),
        ((8, 9), (), "default"),
        ((9, 0), (), "default"),
        ((10, 0), (), None),
        ((11, 0), (), None),
        ((12, 0), ("sm_120a",), "cake"),
        ((12, 0), (), None),
        ((12, 1), ("sm_120a", "sm_121a"), "cake"),
    ],
)
def test_nvfp4_paged_backend_names_the_device_kernel(
    monkeypatch, capability, arches, backend
):
    cake_jit = _cake_jit(arches)
    modules = {"flashinfer.experimental.cake_qsa_nvfp4.cake_jit": cake_jit}
    monkeypatch.setattr(importlib, "import_module", modules.__getitem__)
    assert qsa_nvfp4.qsa_nvfp4_paged_backend(capability) == backend
    assert qsa_nvfp4.qsa_nvfp4_paged_backend(None) is None


def test_nvfp4_paged_backend_without_the_cake_package(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(importlib, "import_module", missing)
    assert qsa_nvfp4.qsa_nvfp4_paged_backend((12, 1)) is None
    assert qsa_nvfp4.qsa_nvfp4_paged_backend((9, 0)) == "default"


@pytest.mark.parametrize(
    "capability, primts, arches, backend",
    [
        ((7, 5), False, (), None),
        ((8, 0), False, (), "default"),
        ((8, 6), False, (), "default"),
        ((8, 7), False, (), "default"),
        ((8, 9), False, (), "default"),
        ((9, 0), False, (), "default"),
        ((10, 0), True, (), None),
        ((11, 0), True, (), None),
        ((12, 0), False, ("sm_120a",), "cake"),
        ((12, 1), False, ("sm_120a",), None),
        ((12, 1), False, ("sm_120a", "sm_121a"), "cake"),
    ],
)
def test_nvfp4_gate_admits_the_devices_a_backend_serves(
    monkeypatch, capability, primts, arches, backend
):
    """SM80-90 (the default kernel), the SM100 family with Thor (PrimTS) and the
    capabilities Cake exports a library for pass; nothing else does."""
    # model.py and qsa.py import each other: the model has to be entered first.
    import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
    from vllm.models.qwen4_exp.nvidia import qsa

    cake_jit = _cake_jit(arches)
    modules = {"flashinfer.experimental.cake_qsa_nvfp4.cake_jit": cake_jit}
    platform = SimpleNamespace(
        get_device_capability=lambda: capability,
        is_device_capability_family=lambda family: primts,
    )
    monkeypatch.setattr(importlib, "import_module", modules.__getitem__)
    monkeypatch.setattr(qsa, "current_platform", platform)
    monkeypatch.setattr(qsa, "validate_qsa_nvfp4_runtime", lambda: None)
    impl = dict(
        num_heads=16,
        head_size=256,
        scale=256**-0.5,
        num_kv_heads=2,
        kv_cache_dtype="nvfp4",
    )
    if backend is None and not primts:
        with pytest.raises(NotImplementedError, match="QSA NVFP4 is not supported"):
            qsa.Qwen4ExpQSAImpl(**impl)
        return
    assert qsa.Qwen4ExpQSAImpl(**impl).nvfp4_paged_backend == backend
