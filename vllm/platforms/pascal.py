# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from qr0n/p100-vllm, patch 0003 (Apache-2.0).
"""Make Triton-generated PTX assemble on Pascal (sm_6x).

Triton lowers atomics with a memory-ordering qualifier (``tl.atomic_add`` and
friends default to ``sem="acq_rel"``) to PTX such as
``atom.global.gpu.acq_rel.add.u32``. The ``.relaxed/.acquire/.release/
.acq_rel`` qualifiers, ``ld.acquire``/``st.release`` and ``fence.*`` all
require sm_70, so ptxas rejects them for sm_60/61. So do the L1/L2 cache
eviction hints Inductor emits for ``eviction_policy``.

Pre-Volta hardware gets the same ordering from a plain (relaxed) atomic or a
volatile load/store bracketed by ``membar``. This module rewrites the PTX text
after Triton generates it and before ptxas sees it, only when the target is
sm_60 or sm_61.
"""

from functools import cache, wraps
from types import ModuleType

import regex as re

from vllm.logger import init_logger

logger = init_logger(__name__)

_MEMORY_ORDERS = {"relaxed", "acquire", "release", "acq_rel", "sc"}
_MEMBAR = {"cta": "membar.cta;", "gpu": "membar.gl;", "sys": "membar.sys;"}

# Optional predicate, opcode, dotted qualifiers, operands.
_INSN = re.compile(
    r"^(?P<indent>\s*)(?P<pred>@!?%\w+\s+)?"
    r"(?P<op>atom|red|ld|st|fence)(?P<quals>(?:\.\w+)+)(?P<rest>.*)$"
)


# Cache-eviction / L2 prefetch-size hints (e.g. Inductor's eviction_policy=
# "evict_last" -> ld.global.L1::evict_last) need sm_70+/sm_75+. They only steer
# cache policy, so on Pascal they are dropped.
_CACHE_HINT = re.compile(
    r"\.L1::(?:evict_\w+|no_allocate)|\.L2::(?:evict_\w+|64B|128B|256B)"
)


def _rewrite_line(line: str) -> list[str]:
    if ("ld." in line or "st." in line) and "::" in line:
        line = _CACHE_HINT.sub("", line)
    m = _INSN.match(line)
    if m is None:
        return [line]
    quals = m["quals"].split(".")[1:]
    memory_order = next((q for q in quals if q in _MEMORY_ORDERS), None)
    if memory_order is None:
        return [line]
    scope = next((q for q in quals if q in _MEMBAR), "gpu")
    fence = m["indent"] + (m["pred"] or "") + _MEMBAR[scope]
    op = m["op"]

    if op == "fence":
        return [fence]

    kept = [q for q in quals if q not in _MEMORY_ORDERS]
    if op in ("ld", "st"):
        # ld/st take .volatile instead of a scope on sm_6x.
        kept = ["volatile"] + [q for q in kept if q not in _MEMBAR]
    new = f"{m['indent']}{m['pred'] or ''}{op}.{'.'.join(kept)}{m['rest']}"

    before = memory_order in ("release", "acq_rel", "sc")
    after = memory_order in ("acquire", "acq_rel", "sc")
    return ([fence] if before else []) + [new] + ([fence] if after else [])


def rewrite_ptx_for_pascal(ptx: str) -> str:
    out: list[str] = []
    for line in ptx.splitlines():
        out.extend(_rewrite_line(line))
    return "\n".join(out) + ("\n" if ptx.endswith("\n") else "")


def patch_torch_has_triton() -> None:
    """Let Dynamo treat Triton kernels as kernels on sm_6x.

    ``torch.utils._triton.has_triton()`` hard-codes CUDA capability >= 7.0.
    When it is False, Dynamo does not recognise a Triton ``JITFunction`` launched
    inside a compiled region (e.g. the FLA gated RMSNorm in Qwen3.5/3.8 GDN
    layers) and tries to trace through Triton's Python launcher, failing with
    "torch.* op returned non-Tensor". With the "eager" compile backend the
    captured kernel is simply launched, which works on Pascal once the PTX is
    rewritten (below). Rebinding every module-level reference to the original
    function is needed because several torch modules import it by name.
    """
    import sys

    import torch.utils._triton as torch_triton

    orig = torch_triton.has_triton
    if getattr(orig, "_vllm_pascal", False):
        return

    @cache
    @wraps(orig)
    def has_triton() -> bool:
        if orig():
            return True
        if not torch_triton.has_triton_package():
            return False
        import torch
        from torch._inductor.config import triton_disable_device_detection

        return (
            not triton_disable_device_detection
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability() in {(6, 0), (6, 1)}
        )

    has_triton._vllm_pascal = True  # type: ignore[attr-defined]
    for module in list(sys.modules.values()):
        if isinstance(module, ModuleType) and vars(module).get("has_triton") is orig:
            vars(module)["has_triton"] = has_triton


def patch_triton_for_pascal() -> None:
    """Rewrite PTX for kernels targeting SM60 or SM61."""
    try:
        from triton.backends.nvidia.compiler import CUDABackend
    except ImportError:
        return
    if getattr(CUDABackend.make_ptx, "_vllm_pascal", False):
        return
    orig = CUDABackend.make_ptx

    @wraps(orig)
    def make_ptx(self, src, metadata, opt, capability):
        ptx = orig(self, src, metadata, opt, capability)
        if int(capability) in (60, 61):
            ptx = rewrite_ptx_for_pascal(ptx)
        return ptx

    make_ptx._vllm_pascal = True  # type: ignore[attr-defined]
    CUDABackend.make_ptx = make_ptx
    logger.debug("Patched Triton PTX generation for pre-Volta GPUs.")


@cache
def enable_pascal_triton() -> None:
    """Enable pre-Volta PTX lowering before Dynamo snapshots Triton support."""
    patch_triton_for_pascal()
    patch_torch_has_triton()
