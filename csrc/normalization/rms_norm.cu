#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "fastcsmilu/rms_norm.h"

namespace fastcsmilu {
namespace {
constexpr int kThreads = 256;

// One block per row. Shared memory avoids assuming a specific hardware warp size.
template <typename T>
__global__ void rms_norm(const T* x, const T* weight, T* out, int width, float eps) {
  __shared__ float partial[kThreads];
  const int tid = threadIdx.x;
  const size_t base = static_cast<size_t>(blockIdx.x) * width;
  float sum = 0.0f;
  for (int col = tid; col < width; col += kThreads) {
    const float v = static_cast<float>(x[base + col]);
    sum += v * v;
  }
  partial[tid] = sum;
  __syncthreads();
  for (int step = kThreads / 2; step > 0; step /= 2) {
    if (tid < step) partial[tid] += partial[tid + step];
    __syncthreads();
  }
  const float scale = rsqrtf(partial[0] / width + eps);
  for (int col = tid; col < width; col += kThreads) {
    const float v = static_cast<float>(x[base + col]);
    out[base + col] = static_cast<T>(v * scale * static_cast<float>(weight[col]));
  }
}

template <typename T>
void launch(const void* x, const void* w, void* out, int rows, int width,
            float eps, cudaStream_t stream) {
  rms_norm<T><<<rows, kThreads, 0, stream>>>(
      static_cast<const T*>(x), static_cast<const T*>(w),
      static_cast<T*>(out), width, eps);
}
}  // namespace

void launch_rms_norm(const void* x, const void* w, void* out, int rows,
                     int width, float eps, DType dtype, cudaStream_t stream) {
  switch (dtype) {
    case DType::F32: return launch<float>(x, w, out, rows, width, eps, stream);
    case DType::F16: return launch<__half>(x, w, out, rows, width, eps, stream);
    case DType::BF16: return launch<__nv_bfloat16>(x, w, out, rows, width, eps, stream);
  }
}
}  // namespace fastcsmilu
