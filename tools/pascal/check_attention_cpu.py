# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only source-level validation of Pascal paged attention, run from vLLM root.

No Triton, CUDA, PyTorch, model weights, JIT, or native build tools are loaded.
The launcher and kernel bodies are evaluated as ordinary Python over NumPy.
"""

import ast
import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class Tile(np.ndarray):
    def to(self, dtype):
        return self.astype(dtype)


def tile(x):
    return np.asarray(x).view(Tile)


class Buffer:
    def __init__(self, tensor, index=0, counts=None):
        self.tensor, self.index, self.counts = tensor, index, counts

    def __add__(self, extra):
        return Buffer(self.tensor, self.index + extra, self.counts)

    @property
    def shape(self):
        return self.tensor.shape

    @property
    def dtype(self):
        return SimpleNamespace(element_ty=self.tensor.dtype)

    def stride(self, dim):
        return self.tensor.strides[dim] // self.tensor.itemsize


def indices(p, mask):
    index, mask = np.broadcast_arrays(p.index, mask)
    if np.any(index[mask] < 0) or np.any(index[mask] >= p.tensor.size):
        raise AssertionError(
            f"unmasked out-of-range access to {p.tensor.shape}: {index[mask]}"
        )
    return index, mask


def load(p, mask=True, other=0):
    index, mask = indices(p, mask)
    result = np.full(index.shape, other, dtype=p.tensor.dtype)
    result[mask] = p.tensor.reshape(-1)[index[mask]]
    return tile(result)


def store(p, value, mask=True):
    index, mask = indices(p, mask)
    index, value, mask = np.broadcast_arrays(index, value, mask)
    p.tensor.reshape(-1)[index[mask]] = value[mask]
    if p.counts is not None:
        np.add.at(p.counts.reshape(-1), index[mask], 1)


def op(func):
    return lambda *args, **kwargs: tile(func(*args, **kwargs))


program = ()


class Kernel:
    def __init__(self, func):
        self.func = func

    def __getitem__(self, grid):
        def launch(**kwargs):
            kwargs.pop("num_stages", None)
            kwargs.pop("num_warps", None)
            global program
            for program in itertools.product(*(range(n) for n in grid)):
                self.func(**kwargs)

        return launch


tl = SimpleNamespace(
    program_id=lambda idx: tile(program[idx]),
    arange=op(np.arange),
    load=load,
    store=store,
    int64=np.int64,
    int32=np.int32,
    int1=np.bool_,
    float32=np.float32,
    constexpr=None,
    maximum=op(np.maximum),
    minimum=op(np.minimum),
    max=op(np.max),
    exp=op(np.exp),
    sum=op(np.sum),
    where=op(np.where),
    zeros=op(np.zeros),
    full=op(np.full),
    dot=lambda a, b: tile(np.asarray(a, np.float32) @ np.asarray(b, np.float32)),
)
triton = SimpleNamespace(
    cdiv=lambda a, b: (a + b - 1) // b,
    next_power_of_2=lambda n: 1 << (int(n) - 1).bit_length(),
)
float8_info = SimpleNamespace(min=-448.0, max=448.0)
TILE_SIZE = 16

helper_path = Path("vllm/v1/attention/ops/triton_attention_helpers.py")
pascal_path = helper_path.with_name("pascal_splitd_attention.py")
unified_path = helper_path.with_name("triton_unified_attention.py")
test_path = Path("tests/kernels/attention/test_triton_unified_attention.py")
trees = {
    p: ast.parse(p.read_text(), feature_version=(3, 10))
    for p in (helper_path, pascal_path, unified_path, test_path)
}
names = {
    helper_path: [
        "apply_softcap",
        "cdiv_fn",
        "compute_kv_seq_mask",
        "compute_tile_loop_bounds",
        "init_softmax_M",
        "resolve_seq_and_query_len",
        "softmax_step",
        "store_segm_reduce_scalars",
        "find_seq_idx",
    ],
    pascal_path: ["kernel_pascal_decode_attention", "kernel_splitd_attention"],
    unified_path: [
        "_pascal_splitd_attention",
        "_reduce_pascal_segments",
        "reduce_segments",
    ],
}
for p, required in names.items():
    for name in required:
        func = next(
            x
            for x in trees[p].body
            if isinstance(x, ast.FunctionDef) and x.name == name
        )
        func.decorator_list = []
        func.body = [x for x in func.body if not isinstance(x, ast.ImportFrom)]
        exec(ast.unparse(func), globals())
for name in (
    "kernel_pascal_decode_attention",
    "kernel_splitd_attention",
    "reduce_segments",
):
    globals()[name] = Kernel(globals()[name])


def verify(q_lens, kv_lens, d, heads, segmented, window):
    rng = np.random.default_rng(407)
    n, page, segments = len(q_lens), 16, 4
    h, hkv = heads
    gqa = h // hkv
    max_pages = (max(kv_lens) + page - 1) // page
    page_table = rng.permutation(n * max_pages).reshape(n, max_pages).astype(np.int32)
    offsets = np.array([0, *np.cumsum(q_lens)], np.int32)
    q = rng.normal(size=(sum(q_lens), h, d)).astype(np.float16)
    k, v = [
        rng.normal(size=(n * max_pages, page, hkv, d)).astype(np.float16)
        for _ in range(2)
    ]
    out = np.full_like(q, np.nan)
    counts = np.zeros(q.shape, np.uint8)
    seg = (q.shape[0], h, segments)
    scratch = [
        Buffer(np.full(shape, np.nan, np.float32)) for shape in ((*seg, d), seg, seg)
    ]
    bm = max(16, 1 << (gqa - 1).bit_length())
    bq = bm // gqa
    with np.errstate(divide="ignore", invalid="ignore"):
        globals()["_pascal_splitd_attention"](
            Buffer(q),
            Buffer(k),
            Buffer(v),
            Buffer(out, counts=counts),
            Buffer(offsets),
            max(q_lens),
            Buffer(np.array(kv_lens, np.int32)),
            Buffer(page_table),
            0.0,
            None,
            d**-0.5,
            (window - 1, 0),
            True,
            None,
            False,
            0,
            False,
            q.shape[0] // bq + n,
            bq,
            bm,
            n,
            h,
            gqa,
            d,
            d,
            segmented,
            segments,
            *scratch,
            True,  # SM60
        )
    np.testing.assert_array_equal(counts, 1)
    ref = np.empty(q.shape, np.float32)
    for seq, (ql, kv) in enumerate(zip(q_lens, kv_lens)):
        keys = k[page_table[seq]].reshape(-1, hkv, d).astype(np.float32)
        vals = v[page_table[seq]].reshape(-1, hkv, d).astype(np.float32)
        for i in range(ql):
            hi = kv - ql + i + 1
            lo = max(0, hi - window) if window else 0
            head_map = np.arange(h) // gqa
            logits = (
                np.einsum(
                    "hd,shd->hs",
                    q[offsets[seq] + i].astype(np.float32),
                    keys[lo:hi, head_map],
                )
                * d**-0.5
            )
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            ref[offsets[seq] + i] = np.einsum("hs,shd->hd", p, vals[lo:hi, head_map])
    np.testing.assert_allclose(out, ref, rtol=1e-2, atol=1.5e-2)
    return np.abs(out - ref).max()


if __name__ == "__main__":
    results = []
    # Local (query heads, KV heads) for tensor parallel sizes 1, 2 and 4.
    # The 35B model replicates its two KV heads at TP4.
    geometries = [(16, 2), (8, 1), (4, 1), (24, 4), (12, 2), (6, 1)]
    for d, heads, window in itertools.product((256, 512), geometries, (0, 17)):
        for segmented in (False, True):
            results.append(verify([1, 0, 1], [31, 17, 47], d, heads, segmented, window))
        results.append(verify([17, 1, 13], [47, 31, 43], d, heads, False, window))
    print(
        f"{len(results)} CPU source simulations passed. "
        f"Maximum absolute deviation {max(results):.6g}."
    )
