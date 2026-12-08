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

__device__ __forceinline__ float dot8(const Half8& weights,
                                      const Half8& activations, float sum) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 a = __half22float2(activations.pairs[j]);
    const float2 b = __half22float2(weights.pairs[j]);
    sum = fmaf(a.x, b.x, sum);
    sum = fmaf(a.y, b.y, sum);
  }
  return sum;
}

// A warp reuses one weight row across all M inputs. Each supported N is a
// multiple of four, so all four warps in a block always own a complete row.
template <int M>
__device__ __forceinline__ void row_projection(const half* __restrict__ input,
                                               const half* __restrict__ weight,
                                               half* __restrict__ output, int n,
                                               int k) {
  const int packs = k / 8;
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
      sums[m] = dot8(weights, activations, sums[m]);
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      sums[m] += __shfl_down_sync(0xffffffff, sums[m], offset);
    }
    if (lane == 0) output[m * n + row] = __float2half_rn(sums[m]);
  }
}

template <int M, int Hidden>
__global__ void __launch_bounds__(kThreads)
    gp100_lm_head(const half* __restrict__ input,
                  const half* __restrict__ weight, half* __restrict__ output) {
  row_projection<M>(input, weight, output, kVocabShard, Hidden);
}

template <int M>
__global__ void __launch_bounds__(kThreads)
    gp100_mtp_projection(const half* __restrict__ input,
                         const half* __restrict__ weight,
                         half* __restrict__ output, int n, int k) {
  row_projection<M>(input, weight, output, n, k);
}

// GDN has few output rows per rank. Give each token/row a full CTA
// to parallelize its dot product, then reduce the eight FP32 warp sums.
constexpr int kBaRows = 24;
constexpr int kBaThreads = 256;
template <int Rows, int Hidden>
__global__ void __launch_bounds__(kBaThreads)
    gp100_ba_projection(const half* __restrict__ input,
                        const half* __restrict__ weight,
                        half* __restrict__ output) {
  const int m = blockIdx.y;
  const int row = blockIdx.x;
  constexpr int packs = Hidden / 8;
  const auto* x = reinterpret_cast<const uint4*>(input) + m * packs;
  const auto* w = reinterpret_cast<const uint4*>(weight) + row * packs;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < packs; i += kBaThreads) {
    Half8 activations, weights;
    activations.vec = __ldg(x + i);
    weights.vec = __ldg(w + i);
    sum = dot8(weights, activations, sum);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  }
  __shared__ float warp_sums[kBaThreads / 32];
  if (threadIdx.x % 32 == 0) warp_sums[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    sum = threadIdx.x < kBaThreads / 32 ? warp_sums[threadIdx.x] : 0.0f;
#pragma unroll
    for (int offset = kBaThreads / 64; offset > 0; offset /= 2) {
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (threadIdx.x == 0) output[m * Rows + row] = __float2half_rn(sum);
  }
}

template <int Hidden>
void launch_lm_head(const half* x, const half* w, half* y, int64_t m,
                    cudaStream_t stream) {
  constexpr int blocks = kVocabShard / (kThreads / 32);
  switch (m) {
    case 1:
      gp100_lm_head<1, Hidden><<<blocks, kThreads, 0, stream>>>(x, w, y);
      break;
    case 2:
      gp100_lm_head<2, Hidden><<<blocks, kThreads, 0, stream>>>(x, w, y);
      break;
    case 4:
      gp100_lm_head<4, Hidden><<<blocks, kThreads, 0, stream>>>(x, w, y);
      break;
    case 8:
      gp100_lm_head<8, Hidden><<<blocks, kThreads, 0, stream>>>(x, w, y);
      break;
    case 16:
      gp100_lm_head<16, Hidden><<<blocks, kThreads, 0, stream>>>(x, w, y);
      break;
  }
}

// A contiguous view can still start at a byte offset unsuitable for uint4.
void ensure_vector_aligned(Tensor& tensor) {
  if (reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) % alignof(uint4)) {
    tensor = torch::stable::clone(tensor);
  }
}

Tensor pascal_lm_head(Tensor input, Tensor weight) {
  STD_TORCH_CHECK(input.is_cuda() && weight.is_cuda() &&
                      input.get_device_index() == weight.get_device_index(),
                  "pascal_lm_head expects CUDA inputs on the same device");
  STD_TORCH_CHECK(input.scalar_type() == torch::headeronly::ScalarType::Half &&
                      weight.scalar_type() == input.scalar_type(),
                  "pascal_lm_head expects FP16 inputs");
  STD_TORCH_CHECK(
      input.dim() == 2 && weight.dim() == 2 &&
          (input.size(1) == kHidden || input.size(1) == 2048) &&
          weight.size(1) == input.size(1) && weight.size(0) == kVocabShard,
      "pascal_lm_head expects [M, K] and [62080, K], K=2048 or 5120");
  STD_TORCH_CHECK(input.is_contiguous() && weight.is_contiguous(),
                  "pascal_lm_head expects contiguous inputs");
  const int64_t m = input.size(0);
  STD_TORCH_CHECK(m == 1 || m == 2 || m == 4 || m == 8 || m == 16,
                  "pascal_lm_head supports M=1, 2, 4, 8 or 16");
  const torch::stable::accelerator::DeviceGuard guard(input.get_device_index());
  const auto* props = get_device_prop();
  STD_TORCH_CHECK(props->major == 6 && (props->minor == 0 || props->minor == 1),
                  "pascal_lm_head requires SM60 or SM61");
  ensure_vector_aligned(input);
  ensure_vector_aligned(weight);
  auto output = torch::stable::new_empty(input, {m, kVocabShard});
  const auto* x = static_cast<const half*>(input.const_data_ptr());
  const auto* w = static_cast<const half*>(weight.const_data_ptr());
  auto* y = static_cast<half*>(output.data_ptr());
  const auto stream = get_current_cuda_stream(input.get_device_index());
  if (input.size(1) == 2048) {
    launch_lm_head<2048>(x, w, y, m, stream);
  } else {
    launch_lm_head<kHidden>(x, w, y, m, stream);
  }
  STD_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

Tensor pascal_fp16_projection(Tensor input, Tensor weight) {
  STD_TORCH_CHECK(
      input.is_cuda() && weight.is_cuda() &&
          input.get_device_index() == weight.get_device_index(),
      "pascal_fp16_projection expects CUDA inputs on the same device");
  STD_TORCH_CHECK(input.scalar_type() == torch::headeronly::ScalarType::Half &&
                      weight.scalar_type() == input.scalar_type(),
                  "pascal_fp16_projection expects FP16 inputs");
  STD_TORCH_CHECK(
      input.dim() == 2 && weight.dim() == 2 && input.size(1) == weight.size(1),
      "pascal_fp16_projection expects [M, K] and [N, K]");
  STD_TORCH_CHECK(input.is_contiguous() && weight.is_contiguous(),
                  "pascal_fp16_projection expects contiguous inputs");
  const auto m = input.size(0);
  const auto n = weight.size(0);
  const auto k = weight.size(1);
  const bool ba = (n == kBaRows && k == kHidden) || (n == 16 && k == 2048);
  const bool mtp = (n == 1280 && k == 10240) || (n == 3584 && k == kHidden) ||
                   (n == 5120 && k == 1536) || (n == 8704 && k == kHidden) ||
                   (n == 5120 && k == 4352) || (n == 512 && k == 4096) ||
                   (n == 2560 && k == 2048) || (n == 2048 && k == 1024) ||
                   (n == 256 && k == 2048) || (n == 2048 && k == 128);
  const torch::stable::accelerator::DeviceGuard guard(input.get_device_index());
  const auto* props = get_device_prop();
  STD_TORCH_CHECK(props->major == 6 && (props->minor == 0 || props->minor == 1),
                  "pascal_fp16_projection requires SM60 or SM61");
  // Keep the token count symbolic when Dynamo exports a model subgraph.
  // ATen implements bias-free, two-dimensional linear as this matrix product.
  if (!(mtp && (m == 1 || m == 4)) && !(ba && m == 4)) {
    return torch::stable::matmul(input, torch::stable::transpose(weight, 0, 1));
  }
  ensure_vector_aligned(input);
  ensure_vector_aligned(weight);
  auto output = torch::stable::new_empty(input, {m, n});
  const auto* x = static_cast<const half*>(input.const_data_ptr());
  const auto* w = static_cast<const half*>(weight.const_data_ptr());
  auto* y = static_cast<half*>(output.data_ptr());
  const auto stream = get_current_cuda_stream(input.get_device_index());
  const int blocks = n / (kThreads / 32);
  if (ba) {
    if (k == 2048) {
      gp100_ba_projection<16, 2048>
          <<<dim3(16, 4), kBaThreads, 0, stream>>>(x, w, y);
    } else {
      gp100_ba_projection<kBaRows, kHidden>
          <<<dim3(kBaRows, 4), kBaThreads, 0, stream>>>(x, w, y);
    }
  } else if (m == 1) {
    gp100_mtp_projection<1><<<blocks, kThreads, 0, stream>>>(x, w, y, n, k);
  } else {
    gp100_mtp_projection<4><<<blocks, kThreads, 0, stream>>>(x, w, y, n, k);
  }
  STD_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def("pascal_fp16_projection(Tensor input, Tensor weight) -> Tensor");
  ops.def("pascal_lm_head(Tensor input, Tensor weight) -> Tensor");
}
STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  ops.impl("pascal_fp16_projection", TORCH_BOX(&pascal_fp16_projection));
  ops.impl("pascal_lm_head", TORCH_BOX(&pascal_lm_head));
}
