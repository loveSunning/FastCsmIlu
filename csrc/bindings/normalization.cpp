#include <Python.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <cmath>
#include "fastcsmilu/rms_norm.h"

namespace fastcsmilu {
at::Tensor rms_norm(const at::Tensor& x, const at::Tensor& w, double eps) {
  TORCH_CHECK(x.is_cuda() && x.device() == w.device(), "expected same GPU");
  TORCH_CHECK(x.dim() >= 1 && w.dim() == 1 && x.size(-1) == w.size(0),
              "expected x[..., H] and weight[H]");
  TORCH_CHECK(x.scalar_type() == w.scalar_type(), "dtype mismatch");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "expected contiguous inputs");
  TORCH_CHECK(static_cast<float>(eps) > 0 && std::isfinite(static_cast<float>(eps)), "invalid eps");
  const auto width = x.size(-1);
  TORCH_CHECK(width > 0 && width <= INT_MAX - 256, "invalid hidden size");
  const auto rows = x.numel() / width;
  TORCH_CHECK(rows <= INT_MAX, "too many rows");
  DType dtype;
  switch (x.scalar_type()) {
    case at::kFloat: dtype = DType::F32; break;
    case at::kHalf: dtype = DType::F16; break;
    case at::kBFloat16: dtype = DType::BF16; break;
    default: TORCH_CHECK(false, "expected FP16, BF16 or FP32");
  }

  const c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty(x.sizes(), x.options());
  if (rows) {
    launch_rms_norm(x.data_ptr(), w.data_ptr(), out.data_ptr(),
                    static_cast<int>(rows), static_cast<int>(width),
                    static_cast<float>(eps), dtype, c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}
}  // namespace fastcsmilu

TORCH_LIBRARY_FRAGMENT(fastcsmilu, m) {
  m.def("rms_norm(Tensor x, Tensor weight, float eps) -> Tensor");
}
TORCH_LIBRARY_IMPL(fastcsmilu, CUDA, m) {
  m.impl("rms_norm", &fastcsmilu::rms_norm);
}

static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_C", nullptr, -1, nullptr};
PyMODINIT_FUNC PyInit__C() {
  auto* mod = PyModule_Create(&module);
  if (mod) PyModule_AddStringConstant(mod, "arch", FASTCSMILU_ARCH);
  return mod;
}
