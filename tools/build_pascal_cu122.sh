#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build a source wheel against the active container's existing torch+cu122.
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
python=${PYTHON:-${VIRTUAL_ENV:-$repo_dir/.venv}/bin/python}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.2}
export PATH="$(dirname "$python"):$CUDA_HOME/bin:$PATH:$HOME/.local/bin"
export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-"6.0"}
export VLLM_VERSION_OVERRIDE=${VLLM_VERSION_OVERRIDE:-"0.32.0+cu122.sm60"}
export VLLM_TARGET_DEVICE=cuda
export VLLM_USE_PRECOMPILED=0
unset VLLM_PRECOMPILED_WHEEL_LOCATION

uv run --no-project --python "$python" "$python" - <<'PY'
import sysconfig
from pathlib import Path

import torch
from packaging.version import Version

if Version(torch.__version__).base_version != "2.13.0" or torch.version.cuda != "12.2":
    raise SystemExit(
        f"Expected torch 2.13.0 built with CUDA 12.2, found {torch.__version__} "
        f"(CUDA {torch.version.cuda})"
    )
if not (Path(sysconfig.get_path("include")) / "Python.h").is_file():
    raise SystemExit("Install the CPython development headers for the selected Python.")
PY

if ! "$CUDA_HOME/bin/nvcc" --version | grep -q 'release 12\.2,'; then
    echo "Expected CUDA 12.2 nvcc under $CUDA_HOME." >&2
    exit 1
fi

exec uv build --wheel --python "$python" --no-build-isolation
