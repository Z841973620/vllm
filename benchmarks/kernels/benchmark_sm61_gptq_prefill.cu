// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Benchmark-only BLAS comparison; production dispatch is unchanged.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/library.h>

namespace {
at::Tensor benchmark_gemm(const at::Tensor& input, const at::Tensor& weight,
                          bool fp32) {
  TORCH_CHECK(input.is_cuda() && weight.device() == input.device(),
              "expected CUDA tensors on the same device");
  TORCH_CHECK(input.scalar_type() == at::kHalf &&
                  weight.scalar_type() == at::kHalf && input.is_contiguous() &&
                  weight.is_contiguous(),
              "expected contiguous FP16 tensors");
  TORCH_CHECK(
      input.dim() == 2 && weight.dim() == 2 && input.size(1) == weight.size(0),
      "expected input[M,K] and weight[K,N]");
  const c10::cuda::CUDAGuard guard(input.device());
  auto output = at::empty({input.size(0), weight.size(1)}, input.options());
  auto handle = at::cuda::getCurrentCUDABlasHandle();
  const int m = input.size(0), n = weight.size(1), k = input.size(1);
  cublasStatus_t status;
  if (fp32) {
    const float alpha = 1.0f, beta = 0.0f;
    status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                          weight.data_ptr(), CUDA_R_16F, n, input.data_ptr(),
                          CUDA_R_16F, k, &beta, output.data_ptr(), CUDA_R_16F,
                          n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  } else {
    const half alpha = __float2half(1.0f), beta = __float2half(0.0f);
    status = cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                         reinterpret_cast<const half*>(weight.data_ptr()), n,
                         reinterpret_cast<const half*>(input.data_ptr()), k,
                         &beta, reinterpret_cast<half*>(output.data_ptr()), n);
  }
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "cuBLAS status ", int(status));
  return output;
}
}  // namespace

TORCH_LIBRARY(sm61_gptq_bench, m) {
  m.def("gemm(Tensor input, Tensor weight, bool fp32) -> Tensor");
}
TORCH_LIBRARY_IMPL(sm61_gptq_bench, CUDA, m) {
  m.impl("gemm", TORCH_FN(benchmark_gemm));
}
