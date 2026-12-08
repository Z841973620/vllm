// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <algorithm>
#include <limits>
#include <vector>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/macros.h>

#include "torch_utils.h"

namespace {
using torch::headeronly::ScalarType;
using torch::stable::Tensor;

constexpr int kDim = 256;
constexpr int kQueryTile = 1024;
constexpr int kKeyTile = 1024;
constexpr int kSoftmaxThreads = 128;

struct Attention {
  const half *q, *k, *v;
  half* out;
  const int *table, *starts, *length;
  int64_t q_token, q_head, out_token, out_head, k_block, k_slot, v_block,
      v_slot, blocks;
  int q_capacity, k_capacity, page, q_storage;
  float scale;
};

__device__ inline int query_count(const Attention& a) {
  const int begin = a.starts[0], end = a.starts[1];
  return begin >= 0 && end >= begin && end <= a.q_storage &&
                 end - begin <= a.q_capacity
             ? end - begin
             : 0;
}

template <int kHeads>
__global__ void gather_query(Attention a, float* query, int q0) {
  const int row = blockIdx.x, d = threadIdx.x, count = query_count(a);
  const int tok = q0 + row / kHeads - (a.q_capacity - count);
  float value = 0;
  if (tok >= 0 && tok < count)
    value = __half2float(
        a.q[(a.starts[0] + tok) * a.q_token + (row % kHeads) * a.q_head + d]);
  query[row * kDim + d] = value;
}

__global__ void gather_kv(Attention a, float* keys, float* values, int k0) {
  const int row = blockIdx.x, pos = k0 + row, d = threadIdx.x;
  float key = 0, value = 0;
  if (pos < a.length[0]) {
    const int blk = a.table[pos / a.page], slot = pos % a.page;
    if (blk >= 0 && blk < a.blocks) {
      key = __half2float(a.k[blk * a.k_block + slot * a.k_slot + d]);
      value = __half2float(a.v[blk * a.v_block + slot * a.v_slot + d]);
    }
  }
  keys[row * kDim + d] = key;
  values[row * kDim + d] = value;
}

__device__ float warp_max(float value) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1)
    value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, offset));
  return value;
}
__device__ float warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1)
    value += __shfl_xor_sync(0xffffffff, value, offset);
  return value;
}

template <int kHeads>
__global__ void online_softmax(Attention a, const float* __restrict__ scores,
                               float* __restrict__ probabilities, float* maxima,
                               float* sums, float* rescale, int q0, int k0,
                               int cols) {
  const int row = blockIdx.x, tid = threadIdx.x, warp = tid / 32,
            lane = tid % 32;
  const int count = query_count(a);
  const int virtual_q = q0 + row / kHeads;
  const int live_q = virtual_q - (a.q_capacity - count);
  const int length = min(a.length[0], a.k_capacity);
  const int visible =
      live_q >= 0 && live_q < count ? length - a.q_capacity + virtual_q + 1 : 0;
  const int valid = max(0, min(cols, visible - k0));
  const float* row_scores = scores + row * cols;
  float* row_prob = probabilities + row * cols;
  __shared__ float partial[kSoftmaxThreads / 32];
  __shared__ float maximum, correction;
  float biggest = -INFINITY;
  for (int col = tid; col < valid; col += kSoftmaxThreads)
    biggest = fmaxf(biggest, row_scores[col]);
  biggest = warp_max(biggest);
  if (lane == 0) partial[warp] = biggest;
  __syncthreads();
  if (warp == 0) {
    float v = lane < kSoftmaxThreads / 32 ? partial[lane] : -INFINITY;
    v = warp_max(v);
    if (lane == 0) {
      const float previous = k0 ? maxima[row] : -INFINITY;
      maximum = fmaxf(v, previous);
      correction = isfinite(previous) ? __expf(previous - maximum) : 0;
      maxima[row] = maximum;
      rescale[row] = correction;
    }
  }
  __syncthreads();
  float subtotal = 0;
  for (int col = tid; col < cols; col += kSoftmaxThreads) {
    const float weight = col < valid && isfinite(maximum)
                             ? __expf(row_scores[col] - maximum)
                             : 0;
    row_prob[col] = weight;
    subtotal += weight;
  }
  subtotal = warp_sum(subtotal);
  if (lane == 0) partial[warp] = subtotal;
  __syncthreads();
  if (warp == 0) {
    float s = lane < kSoftmaxThreads / 32 ? partial[lane] : 0;
    s = warp_sum(s);
    if (lane == 0) sums[row] = (k0 ? sums[row] * correction : 0) + s;
  }
}

template <int kHeads>
__global__ void merge_output(Attention a, const float* chunk, float* accum,
                             const float* sums, const float* rescale, int q0,
                             bool first, bool last) {
  const int row = blockIdx.x, d = threadIdx.x, i = row * kDim + d;
  float value = chunk[i];
  if (!first) value = fmaf(rescale[row], accum[i], value);
  if (!last) {
    accum[i] = value;
    return;
  }
  const int count = query_count(a),
            tok = q0 + row / kHeads - (a.q_capacity - count);
  if (tok >= 0 && tok < count)
    a.out[(a.starts[0] + tok) * a.out_token + (row % kHeads) * a.out_head + d] =
        __float2half_rn(sums[row] > 0 ? value / sums[row] : 0);
}

void check_blas(cublasStatus_t status) {
  STD_TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,
                  "pascal_prefill_attention cuBLAS failure ",
                  static_cast<int>(status));
}

// PyTorch owns the handle. Leave its original scalar pointer mode in place even
// if a GEMM fails, and preserve its stream and associated cuBLAS workspace.
class HostScalars {
 public:
  explicit HostScalars(cublasHandle_t handle) : handle_(handle) {
    check_blas(cublasGetPointerMode(handle_, &previous_));
    if (previous_ != CUBLAS_POINTER_MODE_HOST)
      check_blas(cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_HOST));
  }
  ~HostScalars() {
    if (previous_ != CUBLAS_POINTER_MODE_HOST)
      (void)cublasSetPointerMode(handle_, previous_);
  }

 private:
  cublasHandle_t handle_;
  cublasPointerMode_t previous_;
};

template <int kHeads>
int64_t workspace_size(int query_capacity, int key_capacity) {
  const int rows = std::min(kQueryTile, query_capacity) * kHeads;
  const int cols = std::min(kKeyTile, key_capacity);
  return 3 * rows * kDim + 2 * cols * kDim + 2 * rows * cols + 3 * rows;
}

template <int kHeads>
void launch_attention(const Attention& a, float* workspace,
                      cublasHandle_t handle, cudaStream_t stream) {
  const int qt = std::min(kQueryTile, a.q_capacity),
            kt = std::min(kKeyTile, a.k_capacity);
  const int capacity = qt * kHeads;
  auto* query = workspace;
  float* keys = query + capacity * kDim;
  float* values = keys + kt * kDim;
  float* scores = values + kt * kDim;
  float* prob = scores + capacity * kt;
  float* accum = prob + capacity * kt;
  float* chunk = accum + capacity * kDim;
  float* maxima = chunk + capacity * kDim;
  float* sums = maxima + capacity;
  float* rescale = sums + capacity;
  const float one = 1, zero = 0;
  for (int q0 = 0; q0 < a.q_capacity; q0 += qt) {
    const int tokens = std::min(qt, a.q_capacity - q0), rows = tokens * kHeads;
    gather_query<kHeads><<<rows, kDim, 0, stream>>>(a, query, q0);
    // Right-align the live queries inside the captured capacity. The largest
    // visible key for virtual row v is length-q_capacity+v, even on replay.
    const int limit = std::max(
        1, std::min(a.k_capacity, a.k_capacity - a.q_capacity + q0 + tokens));
    for (int k0 = 0; k0 < limit; k0 += kt) {
      const int cols = std::min(kt, limit - k0);
      gather_kv<<<cols, kDim, 0, stream>>>(a, keys, values, k0);
      check_blas(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, kDim,
                             &a.scale, keys, kDim, query, kDim, &zero, scores,
                             cols));
      online_softmax<kHeads><<<rows, kSoftmaxThreads, 0, stream>>>(
          a, scores, prob, maxima, sums, rescale, q0, k0, cols);
      check_blas(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, kDim, rows, cols,
                             &one, values, kDim, prob, cols, &zero, chunk,
                             kDim));
      merge_output<kHeads><<<rows, kDim, 0, stream>>>(
          a, chunk, accum, sums, rescale, q0, k0 == 0, k0 + cols == limit);
    }
  }
}

template <int kHeads>
void run_attention(Tensor out, Tensor q, Tensor k, Tensor v, Tensor table,
                   Tensor starts, Tensor lengths,
                   const std::vector<int64_t>& query_lens,
                   const std::vector<int64_t>& kv_lens, double scale,
                   bool multi) {
  constexpr int kSafeLimit = std::numeric_limits<int>::max() - kKeyTile;
  STD_TORCH_CHECK(q.dim() == 3 && q.size(0) > (multi ? 0 : 4) &&
                      q.size(0) <= (multi ? 8192 : kSafeLimit),
                  "invalid Pascal prefill dimensions");
  const int64_t sequences = lengths.numel();
  STD_TORCH_CHECK(
      query_lens.size() == sequences && kv_lens.size() == sequences &&
          (multi ? sequences >= 2 && sequences <= 8 : sequences == 1),
      "invalid Pascal prefill sequence bounds");
  int64_t max_kv = 1, scratch = 0;
  for (int64_t i = 0; i < sequences; ++i) {
    STD_TORCH_CHECK(query_lens[i] >= 0 && query_lens[i] <= q.size(0) &&
                        (!multi || query_lens[i] <= 8192) && kv_lens[i] >= 0 &&
                        kv_lens[i] <= kSafeLimit &&
                        (query_lens[i] == 0 || kv_lens[i] > 0) &&
                        (!multi || kv_lens[i] <= 32768),
                    "invalid Pascal prefill sequence bounds");
    max_kv = std::max(max_kv, kv_lens[i]);
    if (query_lens[i] > 0)
      scratch =
          std::max(scratch, workspace_size<kHeads>(query_lens[i], kv_lens[i]));
  }
  STD_TORCH_CHECK(q.is_cuda(), "pascal_prefill_attention requires CUDA");
  const auto device = q.get_device_index();
  for (const auto* t : {&out, &k, &v, &table, &starts, &lengths})
    STD_TORCH_CHECK(t->is_cuda() && t->get_device_index() == device,
                    "expected all tensors on the same CUDA device");
  STD_TORCH_CHECK(q.scalar_type() == ScalarType::Half &&
                      out.scalar_type() == ScalarType::Half &&
                      k.scalar_type() == ScalarType::Half &&
                      v.scalar_type() == ScalarType::Half,
                  "expected FP16 query, KV and output");
  STD_TORCH_CHECK(q.dim() == 3 && out.dim() == 3 && q.size(0) == out.size(0) &&
                      q.size(1) == kHeads && out.size(1) == kHeads &&
                      q.size(2) == kDim && out.size(2) == kDim &&
                      q.stride(2) == 1 && out.stride(2) == 1,
                  "expected matching [tokens,4/6,256] query and output");
  STD_TORCH_CHECK(k.dim() == 4 && v.dim() == 4 && k.size(0) == v.size(0) &&
                      k.size(0) > 0 && k.size(1) == v.size(1) &&
                      k.size(1) > 0 &&
                      k.size(1) <= std::numeric_limits<int>::max() &&
                      k.size(2) == 1 && v.size(2) == 1 && k.size(3) == kDim &&
                      v.size(3) == kDim && k.stride(3) == 1 && v.stride(3) == 1,
                  "expected paged [blocks,page,1,256] KV");
  STD_TORCH_CHECK(q.size(0) > (multi ? 0 : 4) &&
                      q.size(0) <= (multi ? 8192 : kSafeLimit) && max_kv > 0 &&
                      max_kv <= kSafeLimit,
                  "invalid Pascal prefill dimensions");
  STD_TORCH_CHECK(table.scalar_type() == ScalarType::Int && table.dim() == 2 &&
                      table.size(0) == sequences && table.stride(1) == 1 &&
                      table.size(1) >= (max_kv + k.size(1) - 1) / k.size(1) &&
                      lengths.scalar_type() == ScalarType::Int &&
                      lengths.dim() == 1 && lengths.stride(0) == 1 &&
                      starts.scalar_type() == ScalarType::Int &&
                      starts.numel() == sequences + 1 && starts.is_contiguous(),
                  "invalid Pascal prefill paged metadata");

  const torch::stable::accelerator::DeviceGuard guard(device);
  const auto* props = get_device_prop();
  STD_TORCH_CHECK(props->major == 6 && (props->minor == 0 || props->minor == 1),
                  "pascal_prefill_attention requires SM60 or SM61");
  const auto stream = get_current_cuda_stream(device);
  const auto handle = get_current_cuda_blas_handle();
  cudaStream_t handle_stream;
  check_blas(cublasGetStream(handle, &handle_stream));
  STD_TORCH_CHECK(stream == handle_stream,
                  "cuBLAS handle is not on the current stream");
  const HostScalars host_scalars(handle);
  const Attention a{static_cast<const half*>(q.const_data_ptr()),
                    static_cast<const half*>(k.const_data_ptr()),
                    static_cast<const half*>(v.const_data_ptr()),
                    static_cast<half*>(out.data_ptr()),
                    static_cast<const int*>(table.const_data_ptr()),
                    static_cast<const int*>(starts.const_data_ptr()),
                    static_cast<const int*>(lengths.const_data_ptr()),
                    q.stride(0),
                    q.stride(1),
                    out.stride(0),
                    out.stride(1),
                    k.stride(0),
                    k.stride(1),
                    v.stride(0),
                    v.stride(1),
                    k.size(0),
                    static_cast<int>(q.size(0)),
                    static_cast<int>(max_kv),
                    static_cast<int>(k.size(1)),
                    static_cast<int>(q.size(0)),
                    static_cast<float>(scale)};
  if (scratch == 0) return;
  auto workspace = torch::stable::new_empty(q, {scratch}, ScalarType::Float);
  for (int64_t i = 0; i < sequences; ++i) {
    if (query_lens[i] == 0) continue;
    Attention row = a;
    row.table += i * table.stride(0);
    row.starts += i;
    row.length += i;
    row.q_capacity = static_cast<int>(query_lens[i]);
    row.k_capacity = static_cast<int>(kv_lens[i]);
    launch_attention<kHeads>(row, static_cast<float*>(workspace.data_ptr()),
                             handle, stream);
  }
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}
void dispatch_attention(Tensor out, Tensor q, Tensor k, Tensor v, Tensor table,
                        Tensor starts, Tensor lengths,
                        const std::vector<int64_t>& query_lens,
                        const std::vector<int64_t>& kv_lens, double scale,
                        bool multi) {
  STD_TORCH_CHECK(q.dim() == 3 && (q.size(1) == 4 || q.size(1) == 6),
                  "expected four or six query heads");
  if (q.size(1) == 4)
    run_attention<4>(out, q, k, v, table, starts, lengths, query_lens, kv_lens,
                     scale, multi);
  else
    run_attention<6>(out, q, k, v, table, starts, lengths, query_lens, kv_lens,
                     scale, multi);
}

void pascal_prefill_attention(Tensor out, Tensor q, Tensor k, Tensor v,
                              Tensor table, Tensor starts, Tensor lengths,
                              int64_t max_kv, double scale) {
  dispatch_attention(out, q, k, v, table, starts, lengths, {q.size(0)},
                     {max_kv}, scale, false);
}

void pascal_prefill_attention_multi(Tensor out, Tensor q, Tensor k, Tensor v,
                                    Tensor table, Tensor starts, Tensor lengths,
                                    std::vector<int64_t> query_lens,
                                    std::vector<int64_t> kv_lens,
                                    double scale) {
  dispatch_attention(out, q, k, v, table, starts, lengths, query_lens, kv_lens,
                     scale, true);
}
}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "pascal_prefill_attention(Tensor(a!) out, Tensor q, Tensor k, Tensor v, "
      "Tensor table, Tensor starts, Tensor lengths, int max_kv, float scale) "
      "-> ()");
  ops.def(
      "pascal_prefill_attention_multi(Tensor(a!) out, Tensor q, Tensor k, "
      "Tensor v, Tensor table, Tensor starts, Tensor lengths, int[] "
      "query_lens, "
      "int[] kv_lens, float scale) -> ()");
}
STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, ops) {
  ops.impl("pascal_prefill_attention", TORCH_BOX(&pascal_prefill_attention));
  ops.impl("pascal_prefill_attention_multi",
           TORCH_BOX(&pascal_prefill_attention_multi));
}
