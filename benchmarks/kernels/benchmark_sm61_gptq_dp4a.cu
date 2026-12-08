// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Experimental W4A8 DP4A kernels; never registered as a production backend.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <torch/library.h>
#include <tuple>
#include <cstdint>

namespace {
using Quantized = std::tuple<at::Tensor, at::Tensor, at::Tensor>;

template <int B>
__device__ float block_max(float value, float* scratch) {
#pragma unroll
  for (int offset = 16; offset; offset /= 2)
    value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, offset));
  if constexpr (B > 32) {
    if (threadIdx.x % 32 == 0) scratch[threadIdx.x / 32] = value;
    __syncthreads();
#pragma unroll
    for (int warp = 0; warp < B / 32; ++warp)
      value = fmaxf(value, scratch[warp]);
    __syncthreads();
  }
  return value;
}

template <int B, int P>
__global__ void quantize_kernel(const half* input, int8_t* values,
                                float* scales, int32_t* sums, int m, int k) {
  __shared__ float maxima[4];
  __shared__ int warp_sums[4];
  const int token = blockIdx.y, chunk = blockIdx.x, tid = threadIdx.x;
  const int input_index = token * k + chunk * B + tid;
  const int blocks = k / B;
  float residual = __half2float(input[input_index]);
#pragma unroll
  for (int plane = 0; plane < P; ++plane) {
    const float maximum = block_max<B>(fabsf(residual), maxima);
    const float scale = maximum * (1.0f / 127.0f);
    int q = maximum > 0.0f ? __float2int_rn(residual * (127.0f / maximum)) : 0;
    q = max(-127, min(127, q));
    values[plane * m * k + input_index] = static_cast<int8_t>(q);
    int sum = q;
#pragma unroll
    for (int offset = 16; offset; offset /= 2)
      sum += __shfl_xor_sync(0xffffffff, sum, offset);
    if constexpr (B > 32) {
      if (tid % 32 == 0) warp_sums[tid / 32] = sum;
      __syncthreads();
      if (tid == 0) {
        sum = 0;
#pragma unroll
        for (int warp = 0; warp < B / 32; ++warp) sum += warp_sums[warp];
      }
    }
    if (tid == 0) {
      const int index = (plane * m + token) * blocks + chunk;
      scales[index] = scale;
      sums[index] = sum;
    }
    residual = fmaf(-static_cast<float>(q), scale, residual);
    if constexpr (B > 32) __syncthreads();
  }
}

__device__ __forceinline__ int unpack_signed4(uint32_t shuffled) {
  // q0,q1,q2,q3 from ExLlama's even/odd-nibble permutation.
  const uint32_t bytes =
      (shuffled & 0x0000000fu) | ((shuffled >> 8) & 0x00000f00u) |
      ((shuffled << 12) & 0x000f0000u) | ((shuffled << 4) & 0x0f000000u);
  // Each byte becomes signed(q-8), without borrowing from its neighbor.
  return static_cast<int>(((bytes | 0x80808080u) - 0x08080808u) ^ 0x80808080u);
}

template <int M, int P, int B>
__global__ void dp4a_kernel(const int8_t* values, const float* a_scales,
                            const int32_t* a_sums, const uint32_t* weight,
                            const uint32_t* zeros, const half* w_scales,
                            float* partials, int k, int n, int zero_offset) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= n) return;
  const int group = blockIdx.y, groups = k / 128, blocks = k / B;
  const int zero =
      ((__ldg(zeros + group * (n / 8) + col / 8) >> (4 * (col % 8))) & 15) +
      zero_offset;
  const float ws = __half2float(w_scales[group * n + col]);
  const auto* a_words = reinterpret_cast<const int*>(values);
  float output[M] = {};
#pragma unroll
  for (int block = 0; block < 128 / B; ++block) {
    int dot[P][M] = {};
#pragma unroll
    for (int word = 0; word < B / 8; ++word) {
      const int k8 = group * 16 + block * (B / 8) + word;
      const uint32_t packed = __ldg(weight + k8 * n + col);
      const int lo = unpack_signed4(packed);
      const int hi = unpack_signed4(packed >> 8);
#pragma unroll
      for (int plane = 0; plane < P; ++plane) {
#pragma unroll
        for (int row = 0; row < M; ++row) {
          const int offset = (plane * M + row) * (k / 4) + k8 * 2;
          // Both arguments are int: select signed-by-signed DP4A.
          dot[plane][row] =
              __dp4a(lo, __ldg(a_words + offset), dot[plane][row]);
          dot[plane][row] =
              __dp4a(hi, __ldg(a_words + offset + 1), dot[plane][row]);
        }
      }
    }
#pragma unroll
    for (int plane = 0; plane < P; ++plane) {
#pragma unroll
      for (int row = 0; row < M; ++row) {
        const int index =
            (plane * M + row) * blocks + group * (128 / B) + block;
        const int corrected =
            dot[plane][row] + (8 - zero) * __ldg(a_sums + index);
        const float coefficient = __ldg(a_scales + index) * ws;
        output[row] =
            fmaf(static_cast<float>(corrected), coefficient, output[row]);
      }
    }
  }
#pragma unroll
  for (int row = 0; row < M; ++row)
    partials[(row * groups + group) * n + col] = output[row];
}

__global__ void reduce_kernel(const float* partials, half* output, int groups,
                              int n, int elements) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  const int row = index / n, col = index % n;
  float sum = 0.0f;
  for (int group = 0; group < groups; ++group)
    sum += partials[(row * groups + group) * n + col];
  output[index] = __float2half_rn(sum);
}

void require_sm61() {
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 6 && props->minor == 1, "requires SM61");
}

Quantized quantize(const at::Tensor& input, int64_t block, int64_t planes) {
  TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kHalf &&
                  input.is_contiguous() && input.dim() == 2 &&
                  (input.size(0) == 1 || input.size(0) == 4) &&
                  input.size(1) > 0 && input.size(1) % 128 == 0,
              "expected contiguous CUDA FP16 input[M,K], M=1/4, K%128=0");
  TORCH_CHECK((block == 32 || block == 128) && (planes == 1 || planes == 2),
              "block must be 32/128 and planes 1/2");
  const c10::cuda::CUDAGuard guard(input.device());
  require_sm61();
  const int m = input.size(0), k = input.size(1);
  auto values = at::empty({planes, m, k}, input.options().dtype(at::kChar));
  auto scales =
      at::empty({planes, m, k / block}, input.options().dtype(at::kFloat));
  auto sums = at::empty_like(scales, scales.options().dtype(at::kInt));
  const dim3 grid(k / block, m);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
#define QUANT(B, P)                                        \
  quantize_kernel<B, P><<<grid, B, 0, stream>>>(           \
      reinterpret_cast<const half*>(input.data_ptr()),     \
      values.data_ptr<int8_t>(), scales.data_ptr<float>(), \
      sums.data_ptr<int32_t>(), m, k)
  if (block == 32) {
    if (planes == 1) {
      QUANT(32, 1);
    } else {
      QUANT(32, 2);
    }
  } else if (planes == 1) {
    QUANT(128, 1);
  } else {
    QUANT(128, 2);
  }
#undef QUANT
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {values, scales, sums};
}

template <int M, int P>
void launch_dot(const at::Tensor& values, const at::Tensor& a_scales,
                const at::Tensor& a_sums, const at::Tensor& weight,
                const at::Tensor& zeros, const at::Tensor& w_scales,
                at::Tensor& partials, int block, int zero_offset) {
  const int k = values.size(2), n = weight.size(1);
  const dim3 grid((n + 127) / 128, k / 128);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
#define DOT(B)                                               \
  dp4a_kernel<M, P, B><<<grid, 128, 0, stream>>>(            \
      values.data_ptr<int8_t>(), a_scales.data_ptr<float>(), \
      a_sums.data_ptr<int32_t>(),                            \
      reinterpret_cast<const uint32_t*>(weight.data_ptr()),  \
      reinterpret_cast<const uint32_t*>(zeros.data_ptr()),   \
      reinterpret_cast<const half*>(w_scales.data_ptr()),    \
      partials.data_ptr<float>(), k, n, zero_offset)
  if (block == 32) {
    DOT(32);
  } else {
    DOT(128);
  }
#undef DOT
}

at::Tensor matmul(const at::Tensor& values, const at::Tensor& a_scales,
                  const at::Tensor& a_sums, const at::Tensor& weight,
                  const at::Tensor& zeros, const at::Tensor& w_scales,
                  int64_t block, bool v2) {
  TORCH_CHECK(values.is_cuda() && values.dim() == 3 &&
                  values.scalar_type() == at::kChar && values.is_contiguous(),
              "expected contiguous CUDA int8 values[P,M,K]");
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(values.data_ptr()) % alignof(int) == 0,
      "quantized values require four-byte alignment");
  for (const auto* t : {&a_scales, &a_sums, &weight, &zeros, &w_scales})
    TORCH_CHECK(t->device() == values.device() && t->is_contiguous(),
                "expected contiguous tensors on one device");
  const int p = values.size(0), m = values.size(1), k = values.size(2);
  TORCH_CHECK((p == 1 || p == 2) && (m == 1 || m == 4) && k > 0 &&
                  k % 128 == 0 && (block == 32 || block == 128),
              "unsupported shape");
  TORCH_CHECK(a_scales.scalar_type() == at::kFloat &&
                  a_sums.scalar_type() == at::kInt && a_scales.dim() == 3 &&
                  a_scales.size(0) == p && a_scales.size(1) == m &&
                  a_scales.size(2) == k / block &&
                  a_sums.sizes() == a_scales.sizes(),
              "invalid activation scales/sums");
  TORCH_CHECK(weight.scalar_type() == at::kInt && weight.dim() == 2 &&
                  weight.size(0) == k / 8 && weight.size(1) > 0 &&
                  weight.size(1) % 8 == 0,
              "expected shuffled int32 weight[K/8,N], N%8=0");
  const int n = weight.size(1), groups = k / 128;
  TORCH_CHECK(zeros.scalar_type() == at::kInt && zeros.dim() == 2 &&
                  zeros.size(0) == groups && zeros.size(1) == n / 8 &&
                  w_scales.scalar_type() == at::kHalf && w_scales.dim() == 2 &&
                  w_scales.size(0) == groups && w_scales.size(1) == n,
              "expected group128 zero points and FP16 weight scales");
  const c10::cuda::CUDAGuard guard(values.device());
  require_sm61();
  auto partials = at::empty({m, groups, n}, a_scales.options());
  auto output = at::empty({m, n}, a_scales.options().dtype(at::kHalf));
#define LAUNCH(M, P)                                                  \
  launch_dot<M, P>(values, a_scales, a_sums, weight, zeros, w_scales, \
                   partials, block, v2 ? 0 : 1)
  if (m == 1) {
    if (p == 1) {
      LAUNCH(1, 1);
    } else {
      LAUNCH(1, 2);
    }
  } else if (p == 1) {
    LAUNCH(4, 1);
  } else {
    LAUNCH(4, 2);
  }
#undef LAUNCH
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  reduce_kernel<<<(m * n + 255) / 256, 256, 0, stream>>>(
      partials.data_ptr<float>(), reinterpret_cast<half*>(output.data_ptr()),
      groups, n, m * n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

at::Tensor forward(const at::Tensor& input, const at::Tensor& weight,
                   const at::Tensor& zeros, const at::Tensor& w_scales,
                   int64_t block, int64_t planes, bool v2) {
  auto [values, scales, sums] = quantize(input, block, planes);
  return matmul(values, scales, sums, weight, zeros, w_scales, block, v2);
}
}  // namespace

TORCH_LIBRARY(sm61_gptq_dp4a, m) {
  m.def(
      "quantize(Tensor input, int block, int planes) -> (Tensor, Tensor, "
      "Tensor)");
  m.def(
      "matmul(Tensor values, Tensor a_scales, Tensor a_sums, Tensor weight, "
      "Tensor zeros, Tensor w_scales, int block, bool v2) -> Tensor");
  m.def(
      "forward(Tensor input, Tensor weight, Tensor zeros, Tensor w_scales, "
      "int block, int planes, bool v2) -> Tensor");
}
TORCH_LIBRARY_IMPL(sm61_gptq_dp4a, CUDA, m) {
  m.impl("quantize", TORCH_FN(quantize));
  m.impl("matmul", TORCH_FN(matmul));
  m.impl("forward", TORCH_FN(forward));
}
