"""Selection is deterministic. Do not silently retry failed GPU kernels."""

from importlib.util import find_spec

import torch

from .._extension import has_native

_HAS_TRITON = find_spec("triton") is not None
_MAX_TRITON_WIDTH = 16384


def available_backends() -> tuple[str, ...]:
    """Installed candidates on this host. Does not compile or launch a kernel."""
    names = ["reference"]
    if torch.cuda.is_available():
        if has_native:
            names.append("cuda")
        if _HAS_TRITON:
            names.append("triton")
    return tuple(names)


def select_backend(backend, x, weight):
    if backend not in ("auto", "reference", "cuda", "triton"):
        raise ValueError(f"Unknown backend: {backend!r}")
    if backend == "reference":
        return backend
    if not x.is_cuda or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad)):
        if backend == "auto":
            return "reference"
        raise RuntimeError(f"{backend} requires GPU inputs and inference mode or no gradients")
    if backend == "cuda" and not has_native:
        raise RuntimeError("Build FastCsmIlu with FASTCSMILU_BUILD=corex or cuda")
    if backend in ("cuda", "auto") and has_native:
        return "cuda"
    if _HAS_TRITON and x.shape[-1] <= _MAX_TRITON_WIDTH:
        return "triton"
    if backend == "triton":
        raise RuntimeError("Triton must be installed and hidden size must be <= 16384")
    return "reference"
