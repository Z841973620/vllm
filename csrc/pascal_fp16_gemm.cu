// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/macros.h>

#include "torch_utils.h"

namespace {
using torch::stable::Tensor;
constexpr int kHidden = 5120;
constexpr int kVocabShard = 62080;
constexpr int kThreads = 128;

union Half8 {
  uint4 vec;
  half2 pairs[4];
  __device__ Half8() {}
};

// One warp reads a contiguous output row once for all input tokens. Every
// product, partial sum and warp reduction stays in FP32 until the final store.
template <int M>
__global__ void __launch_bounds__(kThreads)
    gp100_lm_head(const half* __restrict__ input,
                  const half* __restrict__ weight, half* __restrict__ output) {
  constexpr int packs = kHidden / 8;
  const int row = blockIdx.x * (kThreads / warpSize) + threadIdx.x / warpSize;
  const int lane = threadIdx.x % warpSize;
  const auto* w = reinterpret_cast<const uint4*>(weight) + row * packs;
  const auto* x = reinterpret_cast<const uint4*>(input);
  float sums[M] = {};
#pragma unroll 2
  for (int i = lane; i < packs; i += warpSize) {
    Half8 weights;
    weights.vec = __ldg(w + i);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      Half8 activations;
      activations.vec = __ldg(x + m * packs + i);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 a = __half22float2(activations.pairs[j]);
        const float2 b = __half22float2(weights.pairs[j]);
        sums[m] = fmaf(a.x, b.x, sums[m]);
        sums[m] = fmaf(a.y, b.y, sums[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      sums[m] += __shfl_down_sync(0xffffffff, sums[m], offset);
    }
    if (lane == 0) output[m * kVocabShard + row] = __float2half_rn(sums[m]);
  }
}

Tensor pascal_lm_head(Tensor input, Tensor weight) {
  STD_TORCH_CHECK(input.is_cuda() && weight.is_cuda() &&
                      input.get_device_index() == weight.get_device_index(),
                  "pascal_lm_head expects CUDA inputs on the same device");
  STD_TORCH_CHECK(input.scalar_type() == torch::headeronly::ScalarType::Half &&
                      weight.scalar_type() == input.scalar_type(),
                  "pascal_lm_head expects FP16 inputs");
  STD_TORCH_CHECK(input.dim() == 2 && weight.dim() == 2 &&
                      input.size(1) == kHidden && weight.size(1) == kHidden &&
                      weight.size(0) == kVocabShard,
                  "pascal_lm_head expects [M, 5120] and [62080, 5120]");
  STD_TORCH_CHECK(input.is_contiguous() && weight.is_contiguous(),
                  "pascal_lm_head expects contiguous inputs");
  const int64_t m = input.size(0);
  STD_TORCH_CHECK(m == 1 || m == 2 || m == 4 || m == 8 || m == 16,
                  "pascal_lm_head supports M=1, 2, 4, 8 or 16");
  const torch::stable::accelerator::DeviceGuard guard(input.get_device_index());
  const auto* props = get_device_prop();
  STD_TORCH_CHECK(props->major == 6 && props->minor == 0,
                  "pascal_lm_head requires SM60");
  // A contiguous view can still start at a byte offset unsuitable for uint4.
  if (reinterpret_cast<uintptr_t>(input.const_data_ptr()) % alignof(uint4)) {
    input = torch::stable::clone(input);
  }
  if (reinterpret_cast<uintptr_t>(weight.const_data_ptr()) % alignof(uint4)) {
    weight = torch::stable::clone(weight);
  }
  auto output = torch::stable::new_empty(input, {m, kVocabShard});
  const auto* x = static_cast<const half*>(input.const_data_ptr());
  const auto* w = static_cast<const half*>(weight.const_data_ptr());
  auto* y = static_cast<half*>(output.data_ptr());
  const auto stream = get_current_cuda_stream(input.get_device_index());
  constexpr int blocks = kVocabShard / (kThreads / 32);
  switch (m) {
    case 1:
      gp100_lm_head<1><<<blocks, kThreads, 0, stream>>>(x, w, y);
      break;
    case 2:
      gp100_lm_head<2><<<blocks, kThreads, 0, stream>>>(x, w, y);
      break;
    case 4:
      gp100_lm_head<4><<<blocks, kThreads, 0, stream>>>(x, w, y);
      break;
    case 8:
      gp100_lm_head<8><<<blocks, kThreads, 0, stream>>>(x, w, y);
      break;
    case 16:
      gp100_lm_head<16><<<blocks, kThreads, 0, stream>>>(x, w, y);
      break;
  }
  STD_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def("pascal_lm_head(Tensor input, Tensor weight) -> Tensor");
}
STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  ops.impl("pascal_lm_head", TORCH_BOX(&pascal_lm_head));
}
