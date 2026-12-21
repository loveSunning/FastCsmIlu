"""Load PyTorch before the native library so its dependencies are available."""

from importlib.util import find_spec

import torch

has_native = find_spec("fastcsmilu._C") is not None
compiled_arch = None

if has_native:
    from . import _C

    compiled_arch = _C.arch
    runtime_arch = getattr(torch, "corex_arch", None)
    if runtime_arch and runtime_arch != compiled_arch:
        raise RuntimeError(
            f"FastCsmIlu target {compiled_arch} does not match PyTorch {runtime_arch}. "
            "Rebuild with the matching COREX_ARCH."
        )

    @torch.library.register_fake("fastcsmilu::rms_norm")
    def _fake_rms_norm(x, weight, eps):
        torch._check(x.dim() >= 1)
        torch._check(weight.dim() == 1)
        torch._check(x.size(-1) == weight.size(0))
        torch._check(x.size(-1) > 0)
        torch._check(x.dtype == weight.dtype)
        return torch.empty_like(x, memory_format=torch.contiguous_format)
