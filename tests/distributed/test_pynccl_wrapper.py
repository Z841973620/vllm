# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm.distributed.device_communicators import pynccl_wrapper as wrapper

pytestmark = pytest.mark.cpu_test

OPTIONAL_SYMBOLS = {
    "ncclCommSuspend",
    "ncclCommResume",
    "ncclCommWindowRegister",
    "ncclCommWindowDeregister",
    "ncclCommQueryProperties",
}


@pytest.fixture
def load_library(monkeypatch):
    monkeypatch.setattr(wrapper.NCCLLibrary, "path_to_library_cache", {})
    monkeypatch.setattr(wrapper.NCCLLibrary, "path_to_dict_mapping", {})

    def load(version=23102, missing=()):
        functions = {
            function.name: Mock(return_value=0)
            for function in wrapper.NCCLLibrary.exported_functions
            if function.name not in missing
        }

        def get_version(pointer):
            ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int))[0] = version
            return 0

        if "ncclGetVersion" in functions:
            functions["ncclGetVersion"].side_effect = get_version
        functions["ncclGetErrorString"].return_value = b"simulated NCCL failure"
        cdll = Mock(return_value=SimpleNamespace(**functions))
        monkeypatch.setattr(wrapper.ctypes, "CDLL", cdll)
        library = wrapper.NCCLLibrary("libnccl-test.so")
        return library, functions, cdll

    return load


@pytest.mark.parametrize("symmetric_memory", [False, True])
@pytest.mark.parametrize(
    "version,missing",
    [
        (22707, {"ncclCommSuspend", "ncclCommResume", "ncclCommQueryProperties"}),
        (22500, OPTIONAL_SYMBOLS),
    ],
)
def test_older_nccl_keeps_basic_collectives(
    monkeypatch, load_library, symmetric_memory, version, missing
):
    monkeypatch.setenv("VLLM_USE_NCCL_SYMM_MEM", str(int(symmetric_memory)))
    library, functions, cdll = load_library(version, missing)

    assert library.ncclGetRawVersion() == version
    library.ncclAllReduce(None, None, 4, 6, 0, None, None)
    functions["ncclAllReduce"].assert_called_once_with(None, None, 4, 6, 0, None, None)
    assert all(not library.has_symbol(name) for name in missing)
    assert all(library.has_symbol(name) for name in OPTIONAL_SYMBOLS - missing)

    cached = wrapper.NCCLLibrary("libnccl-test.so")
    assert cached.ncclGetRawVersion() == version
    assert all(not cached.has_symbol(name) for name in missing)
    cdll.assert_called_once_with("libnccl-test.so")


@pytest.mark.parametrize(
    "name,args",
    [
        ("ncclCommSuspend", (None, 1)),
        ("ncclCommResume", (None,)),
        ("ncclCommWindowRegister", (None, None, 16, 1)),
        ("ncclCommWindowDeregister", (None, None)),
    ],
)
def test_missing_optional_api_fails_when_called(load_library, name, args):
    library, _, _ = load_library(22500, OPTIONAL_SYMBOLS)

    with pytest.raises(RuntimeError, match=name + ".*libnccl-test"):
        getattr(library, name)(*args)


def test_newer_nccl_binds_optional_apis(load_library):
    library, functions, _ = load_library()

    assert library.ncclGetRawVersion() == 23102
    assert all(library.has_symbol(name) for name in OPTIONAL_SYMBOLS)
    library.ncclCommSuspend(None, 1)
    library.ncclCommResume(None)
    library.ncclCommWindowRegister(None, None, 16, 1)
    library.ncclCommWindowDeregister(None, None)
    for name in OPTIONAL_SYMBOLS - {"ncclCommQueryProperties"}:
        functions[name].assert_called_once()
    for function in library.exported_functions:
        assert functions[function.name].restype == function.restype
        assert functions[function.name].argtypes == function.argtypes


@pytest.mark.parametrize("name", ["ncclGetVersion", "ncclAllReduce"])
def test_missing_required_symbol_rejects_library(load_library, name):
    with pytest.raises(AttributeError, match=name):
        load_library(missing={name})
    assert "libnccl-test.so" not in wrapper.NCCLLibrary.path_to_dict_mapping


def test_optional_api_propagates_nccl_errors(load_library):
    library, functions, _ = load_library()
    functions["ncclCommSuspend"].return_value = 7

    with pytest.raises(RuntimeError, match="NCCL error: simulated NCCL failure"):
        library.ncclCommSuspend(None, 1)
