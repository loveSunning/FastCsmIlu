#pragma once

#include <cuda_runtime_api.h>

namespace fastcsmilu {
enum class DType { F32, F16, BF16 };

void launch_rms_norm(const void* x, const void* weight, void* out, int rows,
                     int width, float eps, DType dtype, cudaStream_t stream);
}  // namespace fastcsmilu
