# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise Pascal MoE dispatch with real CPU tensor views, from the vLLM root.

Only the Python expert method is executed. Recording callables replace both
projection kernels and token alignment, so this runs before building vLLM.
"""

import ast
from functools import partial
from math import prod
from pathlib import Path
from types import SimpleNamespace

import torch


def load_expert_method():
    source = Path(
        "vllm/model_executor/layers/fused_moe/experts/triton_moe.py"
    ).read_text()
    tree = ast.parse(source)
    experts = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "TritonWNA16Experts"
    )
    methods = {
        node.name: node for node in experts.body if isinstance(node, ast.FunctionDef)
    }
    namespace = {"torch": torch, "partial": partial}
    # Isolate the real forward method from imports that require built vLLM ops.
    for name in ("_has_pascal_weight_layout", "apply"):
        body = ast.get_source_segment(source, methods[name])
        exec("from __future__ import annotations\n" + body, namespace)
    return namespace


def exercise(ns, case, expected):
    moe = SimpleNamespace(
        quant_config=SimpleNamespace(
            use_int4_w4a16=True,
            use_int8_w8a16=False,
            w1_zp=None,
            w2_zp=None,
            config_name=lambda dtype: None,
        ),
        block_shape=[0, 128],
        quant_dtype=None,
        per_act_token_quant=False,
        _has_pascal_weight_layout=ns["_has_pascal_weight_layout"],
        moe_problem_size=lambda *args: (2, 2, 256, 256, 2),
        adjust_N_for_activation=lambda n, act: n // 2,
        activation=lambda *args: None,
        moe_sum=lambda *args: None,
    )
    w1 = torch.empty(2, 256, 32, dtype=torch.int32).view(torch.uint8)
    w2 = torch.empty(2, 256, 16, dtype=torch.int32).view(torch.uint8)
    moe.w1_scale = torch.empty(2, 256, 2, dtype=torch.float16)
    moe.w2_scale = torch.empty(2, 256, 1, dtype=torch.float16)
    router = torch.empty(2, 2)
    hidden = torch.empty(2, 256, dtype=torch.float16)
    cc = {"P40": (6, 1), "Thor": (11, 0), "GB10": (12, 1)}.get(case, (6, 0))
    weighted = case == "router already applied"
    if case == "strided gate":
        w1 = torch.empty(2, 512, 128, dtype=torch.uint8)[:, ::2]
        assert w1.stride(-1) == 1
    if case == "misaligned down":
        w2 = torch.empty(w2.numel() + 1, dtype=torch.uint8)[1:].view(w2.shape)
        assert w2.is_contiguous() and w2.storage_offset() == 1
    if case == "gate scale FP32":
        moe.w1_scale = moe.w1_scale.float()
    if case == "down scale BF16":
        moe.w2_scale = moe.w2_scale.bfloat16()
    if case == "down scales strided":
        moe.w2_scale = torch.empty(2, 512, 1, dtype=torch.float16)[:, ::2]
    if case == "scale grouped across wrong axis":
        moe.w2_scale = moe.w2_scale.view(2, 128, 2)
    if case in ("router strided", "router already applied"):
        router = torch.empty(2, 4)[:, ::2]
    if case == "router FP16":
        router = router.half()
    if case == "asymmetric gate":
        moe.quant_config.w1_zp = torch.empty(1, dtype=torch.uint8)
    if case == "BF16 input":
        hidden = hidden.bfloat16()

    calls = []
    alignment = []

    def record(backend, *args, **kwargs):
        calls.append((backend, args, kwargs))

    def align(ids, tile, *extras):
        alignment.append(tile)
        return None, None, None

    ns.update(
        current_platform=SimpleNamespace(
            is_cuda=lambda: True, get_device_capability=lambda _: cc
        ),
        envs=SimpleNamespace(VLLM_BATCH_INVARIANT=(case == "batch invariant")),
        tl=SimpleNamespace(float16=torch.float16, bfloat16=torch.bfloat16),
        try_get_optimal_moe_config=lambda *args, **kwargs: {"BLOCK_SIZE_M": 64},
        _resize_cache=lambda tensor, shape: tensor.view(-1)[: prod(shape)].view(shape),
        moe_align_block_size=align,
        moe_kernel_quantize_input=lambda tensor, *args: (tensor, None),
        invoke_fused_moe_wna16_cuda_kernel=partial(record, "cuda"),
        invoke_fused_moe_wna16_triton_kernel=partial(record, "triton"),
    )
    workspace = torch.empty(1024, dtype=hidden.dtype)
    ns["apply"](
        moe,
        torch.empty_like(hidden),
        hidden,
        w1,
        w2,
        router,
        torch.empty(2, 2, dtype=torch.int32),
        None,
        2,
        None,
        None,
        None,
        workspace,
        torch.empty_like(workspace),
        None,
        weighted,
    )
    assert [call[0] for call in calls] == [expected, expected], case
    first, second = [call[1] for call in calls]
    assert first[1] is w1 and second[1] is w2 and first[5] is None
    assert second[5] is router and first[9] is False and second[9] is (not weighted)
    assert alignment == [first[11]["BLOCK_SIZE_M"]] == [second[11]["BLOCK_SIZE_M"]]
    if expected == "cuda":
        assert first[11] == {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 128,
        }


if __name__ == "__main__":
    ns = load_expert_method()
    native = ("P100", "P40", "router already applied")
    fallback = (
        "strided gate",
        "misaligned down",
        "gate scale FP32",
        "down scale BF16",
        "down scales strided",
        "scale grouped across wrong axis",
        "router strided",
        "router FP16",
        "asymmetric gate",
        "BF16 input",
        "batch invariant",
        "Thor",
        "GB10",
    )
    for case in native:
        exercise(ns, case, "cuda")
    for case in fallback:
        exercise(ns, case, "triton")
    print(
        f"{len(native) + len(fallback)} CPU dispatch cases passed for both projections"
    )
