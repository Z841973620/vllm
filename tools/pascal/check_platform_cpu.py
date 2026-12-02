# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check Pascal bootstrap without loading CUDA, NVML, Triton, or vLLM extensions."""

import ast
import sys
from collections import namedtuple
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


def main() -> None:
    path = Path(__file__).resolve().parents[2] / "vllm/platforms/cuda.py"
    tree = ast.parse(path.read_text())
    helper = next(
        fn
        for fn in tree.body
        if isinstance(fn, ast.FunctionDef)
        and fn.name == "_enable_pascal_triton_if_needed"
    )
    capabilities = [(6, 0), (6, 1), (6, 2), (7, 0), (8, 0), (11, 0), (12, 1)]
    cuda = SimpleNamespace(get_device_capability=capabilities.__getitem__)
    hook = Mock()
    module = SimpleNamespace(enable_pascal_triton=hook)
    fake_nvml = SimpleNamespace(
        nvmlDeviceGetHandleByIndex=int,
        nvmlDeviceGetCudaComputeCapability=capabilities.__getitem__,
    )
    namespace = {
        "torch": SimpleNamespace(cuda=cuda),
        "pynvml": fake_nvml,
        "DeviceCapability": namedtuple("DeviceCapability", "major minor"),
        "cache": cache,
        "with_nvml_context": lambda fn: fn,
    }
    platform_names = {"NvmlCudaPlatform", "NonNvmlCudaPlatform"}
    with patch.dict(sys.modules, {"vllm.platforms.pascal": module}):
        for cls in tree.body:
            if not isinstance(cls, ast.ClassDef) or cls.name not in platform_names:
                continue
            method = next(
                fn
                for fn in cls.body
                if getattr(fn, "name", None) == "get_device_capability"
            )
            # Exercise the cached classmethod with mocked native device queries.
            cls.bases = []
            cls.body = [method]
            exec(compile(ast.Module([helper, cls], []), str(path), "exec"), namespace)
            provider = namespace[cls.name]
            provider.visible_device_id_to_physical_device_id = int
            hook.reset_mock()
            for index, expected in enumerate(capabilities):
                assert provider.get_device_capability(index) == expected
                assert provider.get_device_capability(index) == expected
                assert hook.call_count == min(index + 1, 2)

    print("NVML and non-NVML cached getters enable the hook only for SM60/61")


if __name__ == "__main__":
    main()
