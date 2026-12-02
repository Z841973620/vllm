# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check sampled CT INT4 rows against the Pascal dense and expert weight layouts.

Run with one or more HF checkpoint directories. This CPU-only check reads layer 0
gate, up and down projections (expert 0 in a routed model). Dot products use
host arithmetic to isolate indexing and packing from GPU rounding.
"""

import argparse
import json
import math
import struct
from contextlib import ExitStack
from pathlib import Path

GROUP_SIZE = 128
EXPERT_LANES = (0, 4, 1, 5, 2, 6, 3, 7)


def half_scales(bf16: bytes) -> list[float]:
    result = []
    for (word,) in struct.iter_unpack("<H", bf16):
        (fp32,) = struct.unpack("<f", struct.pack("<I", word << 16))
        (fp16,) = struct.unpack("<e", struct.pack("<e", fp32))
        result.append(fp16)
    return result


def check_row(packed: bytes, bf16: bytes, row: int, tp: tuple[int, ...]):
    words = [word for (word,) in struct.iter_unpack("<I", packed)]
    scales = half_scales(bf16)
    k = len(words) * 8
    if k != len(scales) * GROUP_SIZE:
        raise ValueError("scale count does not match the packed row")

    def activation(index):
        return (((13 * index + 7 * row) % 29) - 14) / 8

    codes = [(b >> shift) & 15 for b in packed for shift in (0, 4)]
    reference = math.fsum(
        activation(i) * (code - 8) * scales[i // GROUP_SIZE]
        for i, code in enumerate(codes)
    )

    # Exllama shuffle_4bit_8 places even nibbles in bits 0..15 and odd
    # nibbles in bits 16..31. GPTQv1 adds one to the synthesized zero of 7.
    dense = 0.0
    for i, word in enumerate(words):
        shuffled = 0
        for pair in range(4):
            byte = (word >> (8 * pair)) & 255
            shuffled |= (byte & 15) << (4 * pair)
            shuffled |= (byte >> 4) << (4 * pair + 16)
        for j in range(8):
            code = (shuffled >> (4 * (j // 2) + 16 * (j % 2))) & 15
            if code != codes[8 * i + j]:
                raise ValueError(f"Exllama nibble mismatch at K={8 * i + j}")
            dense += (
                activation(8 * i + j) * (code - (7 + 1)) * scales[8 * i // GROUP_SIZE]
            )

    def expert_dot(shard_words, shard_scales, start):
        value = 0.0
        for i, word in enumerate(shard_words):
            scale = shard_scales[8 * i // GROUP_SIZE]
            for lane in EXPERT_LANES:
                code = (word >> (4 * lane)) & 15
                value += activation(start + 8 * i + lane) * (code - 8) * scale
        return value

    results = [dense, expert_dot(words, scales, 0)]
    for world_size in tp:
        if world_size <= 0 or k % (GROUP_SIZE * world_size):
            raise ValueError(
                f"K={k} cannot split into {world_size} group-aligned shards"
            )
        shard_k = k // world_size
        partials = []
        for start in range(0, k, shard_k):
            end = start + shard_k
            partials.append(
                expert_dot(
                    words[start // 8 : end // 8],
                    scales[start // GROUP_SIZE : end // GROUP_SIZE],
                    start,
                )
            )
        results.append(math.fsum(partials))
    if not all(
        math.isclose(reference, value, rel_tol=1e-12, abs_tol=1e-9) for value in results
    ):
        raise ValueError(f"layout mismatch for row {row}: {reference=} {results=}")
    return k, set(codes), max(abs(value - reference) for value in results)


def check_checkpoint(directory: Path, tp: tuple[int, ...]):
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    suffixes = (
        "layers.0.mlp.gate_proj.weight_packed",
        "layers.0.mlp.experts.0.gate_proj.weight_packed",
    )
    keys = [key for key in weight_map if key.endswith(suffixes)]
    if len(keys) != 1:
        raise ValueError(f"expected one layer-0 gate projection, found {keys}")
    prefix = keys[0].removesuffix("gate_proj.weight_packed")

    rows = values = 0
    levels = set()
    max_error = 0.0
    with ExitStack() as stack:
        files = {}

        def tensor(key):
            name = weight_map[key]
            if name not in files:
                f = stack.enter_context((directory / name).open("rb"))
                (header_size,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(header_size))
                files[name] = f, header, 8 + header_size
            f, header, base = files[name]
            meta = header[key]
            start, end = meta["data_offsets"]
            return f, base + start, end - start, meta["dtype"], meta["shape"]

        for projection in ("gate_proj", "up_proj", "down_proj"):
            stem = prefix + projection
            f, offset, length, dtype, shape = tensor(stem + ".weight_shape")
            if (length, dtype, shape) != (16, "I64", [2]):
                raise ValueError(f"incorrect original-shape tensor for {stem}")
            f.seek(offset)
            n, k = struct.unpack("<qq", f.read(16))
            qw, qoff, qlen, qtype, qshape = tensor(stem + ".weight_packed")
            sc, soff, slen, stype, sshape = tensor(stem + ".weight_scale")
            if (qlen, qtype, qshape) != (n * k // 2, "I32", [n, k // 8]) or (
                slen,
                stype,
                sshape,
            ) != (2 * n * k // GROUP_SIZE, "BF16", [n, k // GROUP_SIZE]):
                raise ValueError(
                    f"incorrect packed-weight or scale metadata for {stem}"
                )
            for row in sorted({0, n // 2 - 1, n // 2, n - 1}):
                qw.seek(qoff + row * (k // 2))
                packed = qw.read(k // 2)
                sc.seek(soff + row * (2 * k // GROUP_SIZE))
                bf16 = sc.read(2 * k // GROUP_SIZE)
                row_k, codes, error = check_row(packed, bf16, row, tp)
                if row_k != k:
                    raise ValueError(f"short packed-weight read for {stem}")
                rows += 1
                values += row_k
                levels.update(codes)
                max_error = max(max_error, error)

    print(
        f"{directory.name}: {rows} rows, {values} INT4 values, "
        f"{len(levels)} levels, TP={tp}, max absolute layout error={max_error:g}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--tp", nargs="+", type=int, default=[2, 4])
    args = parser.parse_args()
    for model in args.models:
        check_checkpoint(model, tuple(args.tp))
