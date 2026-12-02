/*
Copied from https://github.com/turboderp/exllamav2
*/

#ifndef _compat_cuh
#define _compat_cuh

namespace vllm {
namespace gptq {
// atomicAdd for half types, to support CC < 7.x

__device__ __forceinline__ void atomicAdd_half(half* address, half val) {
  unsigned int* address_as_ui =
      (unsigned int*)((char*)address - ((size_t)address & 2));
  const unsigned int shift = (reinterpret_cast<size_t>(address) & 2) ? 16 : 0;
  const unsigned int mask = 0xffffu << shift;
  unsigned int old = *address_as_ui;
  unsigned int assumed;

  do {
    assumed = old;
    const half previous =
        __ushort_as_half(static_cast<unsigned short>(assumed >> shift));
    const unsigned int sum_bits = __half_as_ushort(__hadd(previous, val));
    old = atomicCAS(address_as_ui, assumed,
                    (assumed & ~mask) | (sum_bits << shift));
  } while (assumed != old);
}

// atomicAdd for half2 types

__device__ __forceinline__ void atomicAdd_half2(half2* address, half2 val) {
  unsigned int* address_as_ui = (unsigned int*)address;
  unsigned int old = *address_as_ui;
  unsigned int assumed;
  do {
    assumed = old;
    half2 old_val = *((half2*)&old);
    half2 new_val = __hadd2(old_val, val);
    old = atomicCAS(address_as_ui, assumed, *((unsigned int*)&new_val));
  } while (assumed != old);
}

//
#if defined(__CUDA_ARCH__) || \
    (defined(USE_ROCM) && (HIP_VERSION_MAJOR * 100 + HIP_VERSION_MINOR) < 713)
  #if __CUDA_ARCH__ < 700 || defined(USE_ROCM)

__device__ __forceinline__ void atomicAdd(half* address, half val) {
  atomicAdd_half(address, val);
}

    #if __CUDA_ARCH__ < 600 || defined(USE_ROCM)
__device__ __forceinline__ void atomicAdd(half2* address, half2 val) {
  atomicAdd_half2(address, val);
}
    #endif

  #endif
#endif

}  // namespace gptq
}  // namespace vllm
#endif
