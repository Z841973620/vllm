# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reproduce the SM60 subnormal GPTQ kernel's cancellation on CPU.

Models the finite, constant-activation case in qr0n/p100-vllm patch 0006 at
79788a036ac17edbd718bd272b12da11c1913ece. Each 128-element split-K tile has
four 32-element steps. Each step rounds unsigned nibble products into a pair
of FP16 accumulators before subtracting the FP32 zero-point correction.
The chosen values make the FP32 correction exact. Only FP16 rounding matters.
"""

import math
import struct


def fp16(x: float) -> float:
    return struct.unpack("<e", struct.pack("<e", x))[0]


def shuffled_pairs(nibbles: list[int]) -> list[tuple[float, float]]:
    # ExLlama stores the even nibbles in the low half, the odd in the high half.
    word = sum(q << ((i % 2) * 16 + (i // 2) * 4) for i, q in enumerate(nibbles))
    pairs = []
    for shifted in (word, word >> 8):
        for mask in (0x000F000F, 0x00F000F0):
            pairs.append(struct.unpack("<ee", struct.pack("<I", shifted & mask)))
    return pairs


def donor_tile(x: float, q: list[int], zero: int, scale: float) -> float:
    exponent = 14 - math.frexp(abs(x))[1]
    tile = 0.0
    for step in range(0, 128, 32):
        sums = [0.0, 0.0]
        for j in range(step, step + 32, 8):
            for pair, (lo, hi) in enumerate(shuffled_pairs(q[j : j + 8])):
                # The second and fourth pairs carry 16 times the nibble value.
                activation = fp16(math.ldexp(x, exponent - 4 * (pair % 2)))
                sums[0] = fp16(sums[0] + lo * activation)
                sums[1] = fp16(sums[1] + hi * activation)
        tile += scale * (math.ldexp(sum(sums), 24 - exponent) - zero * 32 * x)
    return fp16(tile)


def main() -> None:
    k = 5120
    x, zero, scale = fp16(1.01), 8, 1 / 32
    for last_delta in (0, 1):
        q = [zero] * k
        q[-1] += last_delta
        predicted = 0.0
        for offset in range(0, k, 128):
            tile = donor_tile(x, q[offset : offset + 128], zero, scale)
            predicted = fp16(predicted + tile)
        reference = fp16(x * scale * last_delta)
        print(
            f"K={k} x={x} nonzero_weights={last_delta} "
            f"reference={reference} donor_cpu={predicted}"
        )
        if last_delta == 0:
            assert predicted == -1.25 and reference == 0
        else:
            assert predicted == -1.21875 and reference > 0


if __name__ == "__main__":
    main()
