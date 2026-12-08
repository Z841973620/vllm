// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/macros.h>

#include "torch_utils.h"

namespace {
using torch::headeronly::ScalarType;
using torch::stable::Tensor;

constexpr int kDim = 256;
constexpr int kTile = 16;
constexpr int kSegments = 128;
constexpr int kWarps = 2;
constexpr int kQueries = 4;

struct alignas(16) HalfVector {
  half2 pairs[4];
};

template <bool Aligned>
__device__ inline void load_eight(const half* ptr, float (&values)[8]) {
  if constexpr (Aligned) {
    const auto vector = *reinterpret_cast<const HalfVector*>(ptr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 pair = __half22float2(vector.pairs[j]);
      values[2 * j] = pair.x;
      values[2 * j + 1] = pair.y;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) values[j] = __half2float(ptr[j]);
  }
}

struct AttentionParams {
  const half *q, *k, *v;
  const int *table, *length, *starts;
  float *partial, *maximum, *denominator;
  int64_t token_stride, head_stride, page_stride, slot_stride;
  float scale;
};

// Each warp owns one query and reuses every loaded K/V vector across its query
// heads. Writes unnormalized FP32 softmax numerators and statistics for
// reduce_segments.
template <int kHeads, int kPage, bool Aligned>
__global__ void pascal_mtp_attention_segments(AttentionParams p) {
  static_assert(kPage % kTile == 0);
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int segment = blockIdx.x;
  const int query_pos = blockIdx.y * kWarps + warp;
  const int start = p.starts[0];
  const int count = p.starts[1] - start;
  const int length = p.length[0];
  const int segment_size =
      ((static_cast<int64_t>(length) + kSegments * kTile - 1) /
       (kSegments * kTile)) *
      kTile;
  const int64_t begin = static_cast<int64_t>(segment) * segment_size;
  const int64_t end = min(static_cast<int64_t>(length), begin + segment_size);
  if (begin >= end || query_pos >= count) return;

  const int token = start + query_pos;
  const int last_visible = length - count + query_pos;
  __shared__ float probabilities[kWarps][kHeads][kTile + 1];
  float query[kHeads][8], acc[kHeads][8] = {};
  float maxima[kHeads], sums[kHeads] = {};
#pragma unroll
  for (int h = 0; h < kHeads; ++h) {
    maxima[h] = -INFINITY;
    load_eight<Aligned>(
        p.q + token * p.token_stride + h * p.head_stride + lane * 8, query[h]);
  }
  for (int64_t base = begin; base < end; base += kTile) {
    // Page boundaries are tile-aligned, including the final partial tile.
    const int64_t cache_offset = p.table[base / kPage] * p.page_stride +
                                 (base % kPage) * p.slot_stride + lane * 8;
#pragma unroll 1
    for (int t = 0; t < kTile; ++t) {
      float key[8];
      load_eight<Aligned>(p.k + cache_offset + t * p.slot_stride, key);
#pragma unroll
      for (int h = 0; h < kHeads; ++h) {
        float dot = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot = fmaf(query[h][j], key[j], dot);
#pragma unroll
        for (int offset = 16; offset; offset >>= 1)
          dot += __shfl_down_sync(0xffffffff, dot, offset);
        if (lane == 0) {
          probabilities[warp][h][t] = base + t < end && base + t <= last_visible
                                          ? dot * p.scale
                                          : -INFINITY;
        }
      }
    }
    __syncwarp();
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      const float score =
          lane < kTile ? probabilities[warp][h][lane] : -INFINITY;
      float maximum = score;
#pragma unroll
      for (int offset = 16; offset; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
      maximum = fmaxf(maximum, maxima[h]);
      const float rescale =
          isfinite(maxima[h]) ? __expf(maxima[h] - maximum) : 0;
      const float probability = isfinite(score) ? __expf(score - maximum) : 0;
      float tile_sum = probability;
#pragma unroll
      for (int offset = 16; offset; offset >>= 1)
        tile_sum += __shfl_xor_sync(0xffffffff, tile_sum, offset);
      sums[h] = sums[h] * rescale + tile_sum;
      maxima[h] = maximum;
      if (lane < kTile) probabilities[warp][h][lane] = probability;
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[h][j] *= rescale;
    }
    __syncwarp();
    // Unused KV slots can hold NaNs. Do not multiply their V by zero.
#pragma unroll 1
    for (int t = 0; t < kTile && base + t < end && base + t <= last_visible;
         ++t) {
      float value[8];
      load_eight<Aligned>(p.v + cache_offset + t * p.slot_stride, value);
#pragma unroll
      for (int h = 0; h < kHeads; ++h) {
        const float probability = probabilities[warp][h][t];
#pragma unroll
        for (int j = 0; j < 8; ++j)
          acc[h][j] = fmaf(probability, value[j], acc[h][j]);
      }
    }
    __syncwarp();
  }
#pragma unroll
  for (int h = 0; h < kHeads; ++h) {
    const int stat = (token * kHeads + h) * kSegments + segment;
    if (lane == 0) {
      p.maximum[stat] = maxima[h];
      p.denominator[stat] = sums[h];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
      p.partial[stat * kDim + lane * 8 + j] = acc[h][j];
  }
}

template <int kHeads, int kPage>
void launch_attention(const AttentionParams& p, cudaStream_t stream) {
  const dim3 grid(kSegments, kQueries / kWarps);
  const uintptr_t addresses = reinterpret_cast<uintptr_t>(p.q) |
                              reinterpret_cast<uintptr_t>(p.k) |
                              reinterpret_cast<uintptr_t>(p.v);
  if ((addresses % 16) == 0 &&
      ((p.token_stride | p.head_stride | p.page_stride | p.slot_stride) % 8) ==
          0)
    pascal_mtp_attention_segments<kHeads, kPage, true>
        <<<grid, kWarps * 32, 0, stream>>>(p);
  else
    pascal_mtp_attention_segments<kHeads, kPage, false>
        <<<grid, kWarps * 32, 0, stream>>>(p);
}

void pascal_mtp_attention(Tensor q, Tensor k, Tensor v, Tensor table,
                          Tensor length, Tensor starts, double scale,
                          Tensor partial, Tensor maximum, Tensor denominator) {
  STD_TORCH_CHECK(q.is_cuda(), "pascal_mtp_attention requires CUDA");
  const auto device = q.get_device_index();
  for (const auto* t :
       {&k, &v, &table, &length, &starts, &partial, &maximum, &denominator})
    STD_TORCH_CHECK(t->is_cuda() && t->get_device_index() == device,
                    "pascal_mtp_attention requires tensors on the same device");
  STD_TORCH_CHECK(q.scalar_type() == ScalarType::Half &&
                      k.scalar_type() == ScalarType::Half &&
                      v.scalar_type() == ScalarType::Half && q.dim() == 3 &&
                      (q.size(1) == 4 || q.size(1) == 6) && q.size(2) == kDim &&
                      q.stride(2) == 1 && k.dim() == 4 && v.dim() == 4 &&
                      k.size(0) == v.size(0) &&
                      ((q.size(1) == 4 && k.size(1) == 544) ||
                       (q.size(1) == 6 && k.size(1) == 800)) &&
                      v.size(1) == k.size(1) && k.size(2) == 1 &&
                      v.size(2) == 1 && k.size(3) == kDim &&
                      v.size(3) == kDim && k.stride(3) == 1 &&
                      v.stride(3) == 1 && k.stride(0) == v.stride(0) &&
                      k.stride(1) == v.stride(1),
                  "unexpected FP16 Q or paged KV layout");
  STD_TORCH_CHECK(table.scalar_type() == ScalarType::Int && table.dim() == 2 &&
                      table.size(0) == 1 && table.stride(1) == 1 &&
                      length.scalar_type() == ScalarType::Int &&
                      length.numel() == 1 &&
                      starts.scalar_type() == ScalarType::Int &&
                      starts.numel() == 2 && starts.is_contiguous(),
                  "invalid single-request metadata");
  const int64_t stats = q.size(0) * q.size(1) * kSegments;
  STD_TORCH_CHECK(partial.scalar_type() == ScalarType::Float &&
                      maximum.scalar_type() == ScalarType::Float &&
                      denominator.scalar_type() == ScalarType::Float &&
                      partial.is_contiguous() && maximum.is_contiguous() &&
                      denominator.is_contiguous() &&
                      partial.numel() >= stats * kDim &&
                      maximum.numel() >= stats && denominator.numel() >= stats,
                  "insufficient contiguous FP32 segment workspace");
  const torch::stable::accelerator::DeviceGuard guard(device);
  const auto* props = get_device_prop();
  STD_TORCH_CHECK(props->major == 6 && (props->minor == 0 || props->minor == 1),
                  "pascal_mtp_attention requires SM60 or SM61");
  AttentionParams p{static_cast<const half*>(q.const_data_ptr()),
                    static_cast<const half*>(k.const_data_ptr()),
                    static_cast<const half*>(v.const_data_ptr()),
                    static_cast<const int*>(table.const_data_ptr()),
                    static_cast<const int*>(length.const_data_ptr()),
                    static_cast<const int*>(starts.const_data_ptr()),
                    static_cast<float*>(partial.data_ptr()),
                    static_cast<float*>(maximum.data_ptr()),
                    static_cast<float*>(denominator.data_ptr()),
                    q.stride(0),
                    q.stride(1),
                    k.stride(0),
                    k.stride(1),
                    static_cast<float>(scale)};
  const cudaStream_t stream = get_current_cuda_stream(device);
  if (q.size(1) == 4)
    launch_attention<4, 544>(p, stream);
  else
    launch_attention<6, 800>(p, stream);
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "pascal_mtp_attention(Tensor q, Tensor k, Tensor v, Tensor table, Tensor "
      "length, "
      "Tensor starts, float scale, Tensor(a!) partial, Tensor(b!) maximum, "
      "Tensor(c!) denominator) -> ()");
}
STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  ops.impl("pascal_mtp_attention", TORCH_BOX(&pascal_mtp_attention));
}
