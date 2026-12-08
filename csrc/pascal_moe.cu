// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/macros.h>

#include "torch_utils.h"

namespace {
using torch::stable::Tensor;
constexpr int kExperts = 256;
constexpr int kHidden = 2048;
constexpr int kIntermediate = 128;
constexpr int kTopK = 8;
constexpr int kThreads = 128;

union Half8 {
  uint4 vec;
  half2 pairs[4];
  __device__ Half8() {}
};
union Half4 {
  uint2 vec;
  half2 pairs[2];
  __device__ Half4() {}
};

__device__ __forceinline__ float warp_sum(float sum) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  }
  return sum;
}

template <typename Index>
__global__ void __launch_bounds__(kThreads)
    gate_up_silu(const half* __restrict__ input,
                 const half* __restrict__ weights,
                 const Index* __restrict__ ids, half* __restrict__ activated) {
  const int slot = blockIdx.y;
  const int row = blockIdx.x * 4 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const auto expert = ids[slot];
  if (expert < 0 || expert >= kExperts) {
    if (lane == 0) activated[slot * kIntermediate + row] = __float2half_rn(0.f);
    return;
  }
  constexpr int packs = kHidden / 8;
  const auto* x =
      reinterpret_cast<const uint4*>(input) + (slot / kTopK) * packs;
  const auto* gate = reinterpret_cast<const uint4*>(weights) +
                     (expert * 2 * kIntermediate + row) * packs;
  const auto* up = gate + kIntermediate * packs;
  float g = 0.f, u = 0.f;
#pragma unroll
  for (int i = lane; i < packs; i += 32) {
    Half8 a, b, c;
    a.vec = __ldg(x + i);
    b.vec = __ldg(gate + i);
    c.vec = __ldg(up + i);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 av = __half22float2(a.pairs[j]);
      const float2 bv = __half22float2(b.pairs[j]);
      const float2 cv = __half22float2(c.pairs[j]);
      g = fmaf(av.x, bv.x, g);
      g = fmaf(av.y, bv.y, g);
      u = fmaf(av.x, cv.x, u);
      u = fmaf(av.y, cv.y, u);
    }
  }
  g = warp_sum(g);
  u = warp_sum(u);
  if (lane == 0) {
    // Match the FP16 GEMM output and silu_and_mul's intermediate rounding.
    g = __half2float(__float2half_rn(g));
    u = __half2float(__float2half_rn(u));
    const half silu = __float2half_rn(g / (1.f + expf(-g)));
    activated[slot * kIntermediate + row] =
        __float2half_rn(__half2float(silu) * u);
  }
}

template <typename Index>
__global__ void __launch_bounds__(kThreads)
    down_weighted(const half* __restrict__ activated,
                  const half* __restrict__ weights,
                  const Index* __restrict__ ids,
                  const float* __restrict__ routing,
                  half* __restrict__ partials) {
  const int slot = blockIdx.y;
  const int row = blockIdx.x * 4 + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const auto expert = ids[slot];
  if (expert < 0 || expert >= kExperts) {
    if (lane == 0) partials[slot * kHidden + row] = __float2half_rn(0.f);
    return;
  }
  constexpr int packs = kIntermediate / 4;
  const auto* x = reinterpret_cast<const uint2*>(activated) + slot * packs;
  const auto* w = reinterpret_cast<const uint2*>(weights) +
                  (expert * kHidden + row) * packs;
  Half4 a, b;
  a.vec = __ldg(x + lane);
  b.vec = __ldg(w + lane);
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float2 av = __half22float2(a.pairs[j]);
    const float2 bv = __half22float2(b.pairs[j]);
    sum = fmaf(av.x, bv.x, sum);
    sum = fmaf(av.y, bv.y, sum);
  }
  sum = warp_sum(sum);
  if (lane == 0) {
    // Router weighting precedes the original GEMM's FP16 output conversion.
    partials[slot * kHidden + row] = __float2half_rn(sum * routing[slot]);
  }
}

__global__ void sum_experts(const half* __restrict__ partials,
                            half* __restrict__ output) {
  const int row = blockIdx.x * kThreads + threadIdx.x;
  const int token = blockIdx.y;
  float sum = 0.f;
#pragma unroll
  for (int slot = 0; slot < kTopK; ++slot) {
    sum += __half2float(partials[(token * kTopK + slot) * kHidden + row]);
  }
  output[token * kHidden + row] = __float2half_rn(sum);
}

void pascal_mtp_moe(Tensor& output, Tensor input, Tensor w1, Tensor w2,
                    Tensor routing, Tensor ids) {
  const auto half_type = torch::headeronly::ScalarType::Half;
  STD_TORCH_CHECK(input.is_cuda(), "pascal_mtp_moe expects CUDA tensors");
  const int device = input.get_device_index();
  for (const auto* tensor : {&output, &w1, &w2, &routing, &ids}) {
    STD_TORCH_CHECK(
        tensor->is_cuda() && tensor->get_device_index() == device &&
            tensor->is_contiguous(),
        "pascal_mtp_moe expects contiguous tensors on one CUDA device");
  }
  STD_TORCH_CHECK(
      input.is_contiguous() && input.scalar_type() == half_type &&
          output.scalar_type() == half_type && w1.scalar_type() == half_type &&
          w2.scalar_type() == half_type,
      "pascal_mtp_moe expects FP16 activations, weights and output");
  STD_TORCH_CHECK(
      input.dim() == 2 && input.size(1) == kHidden &&
          (input.size(0) == 1 || input.size(0) == 2 || input.size(0) == 4),
      "pascal_mtp_moe expects input [M, 2048], M=1, 2 or 4");
  const int m = input.size(0);
  STD_TORCH_CHECK(
      output.dim() == 2 && output.size(0) == m && output.size(1) == kHidden &&
          w1.dim() == 3 && w1.size(0) == kExperts &&
          w1.size(1) == 2 * kIntermediate && w1.size(2) == kHidden &&
          w2.dim() == 3 && w2.size(0) == kExperts && w2.size(1) == kHidden &&
          w2.size(2) == kIntermediate,
      "pascal_mtp_moe expects W1[256, 256, 2048], W2[256, 2048, 128]");
  STD_TORCH_CHECK(
      ids.dim() == 2 && ids.size(0) == m && ids.size(1) == kTopK &&
          routing.dim() == 2 && routing.size(0) == m &&
          routing.size(1) == kTopK &&
          routing.scalar_type() == torch::headeronly::ScalarType::Float &&
          (ids.scalar_type() == torch::headeronly::ScalarType::Int ||
           ids.scalar_type() == torch::headeronly::ScalarType::Long),
      "pascal_mtp_moe expects float32 routing and int32/int64 IDs [M, 8]");
  STD_TORCH_CHECK(
      reinterpret_cast<uintptr_t>(w1.const_data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(w2.const_data_ptr()) % 16 == 0,
      "pascal_mtp_moe expects 16-byte aligned weights");
  const torch::stable::accelerator::DeviceGuard guard(device);
  const auto* props = get_device_prop();
  STD_TORCH_CHECK(props->major == 6 && (props->minor == 0 || props->minor == 1),
                  "pascal_mtp_moe requires SM60 or SM61");
  if (reinterpret_cast<uintptr_t>(input.const_data_ptr()) % 16) {
    input = torch::stable::clone(input);
  }
  auto activated = torch::stable::new_empty(input, {m * kTopK, kIntermediate});
  auto partials = torch::stable::new_empty(input, {m * kTopK, kHidden});
  const auto stream = get_current_cuda_stream(device);
  const auto* x = static_cast<const half*>(input.const_data_ptr());
  const auto* a = static_cast<const half*>(w1.const_data_ptr());
  const auto* b = static_cast<const half*>(w2.const_data_ptr());
  const auto* r = static_cast<const float*>(routing.const_data_ptr());
  auto* h = static_cast<half*>(activated.data_ptr());
  auto* p = static_cast<half*>(partials.data_ptr());
#define LAUNCH_MTP_MOE(Index)                                                  \
  gate_up_silu<Index>                                                          \
      <<<dim3(kIntermediate / 4, m * kTopK), kThreads, 0, stream>>>(           \
          x, a, static_cast<const Index*>(ids.const_data_ptr()), h);           \
  down_weighted<Index><<<dim3(kHidden / 4, m * kTopK), kThreads, 0, stream>>>( \
      h, b, static_cast<const Index*>(ids.const_data_ptr()), r, p)
  if (ids.scalar_type() == torch::headeronly::ScalarType::Int) {
    LAUNCH_MTP_MOE(int32_t);
  } else {
    LAUNCH_MTP_MOE(int64_t);
  }
#undef LAUNCH_MTP_MOE
  sum_experts<<<dim3(kHidden / kThreads, m), kThreads, 0, stream>>>(
      p, static_cast<half*>(output.data_ptr()));
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "pascal_mtp_moe(Tensor(a!) output, Tensor input, Tensor w1, Tensor w2, "
      "Tensor routing, Tensor ids) -> ()");
}
STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  ops.impl("pascal_mtp_moe", TORCH_BOX(&pascal_mtp_moe));
}
