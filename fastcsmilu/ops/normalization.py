import torch

from ..backends.reference import rms_norm as reference_rms_norm
from ..dispatch import select_backend


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Normalize x[..., H] in FP32 and multiply by weight[H]. No in-place writes.

    Explicit GPU backends are inference-only. Auto uses the differentiable
    reference when a gradient is required.
    """
    if x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError("x must have a nonempty hidden dimension")
    if weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError("weight must have shape [x.shape[-1]]")
    if x.device != weight.device:
        raise ValueError("x and weight must be on the same device")
    if x.dtype != weight.dtype or x.dtype not in (
        torch.float16, torch.bfloat16, torch.float32
    ):
        raise TypeError("x and weight must share dtype float16, bfloat16 or float32")
    if not torch.finfo(torch.float32).tiny <= eps <= torch.finfo(torch.float32).max:
        raise ValueError("eps must be a positive, finite, normal FP32 value")

    selected = select_backend(backend, x, weight)
    if selected == "reference":
        return reference_rms_norm(x, weight, eps)
    x, weight = x.contiguous(), weight.contiguous()
    if selected == "cuda":
        return torch.ops.fastcsmilu.rms_norm(x, weight, eps)

    from ..backends.triton.normalization import rms_norm as triton_rms_norm

    return triton_rms_norm(x, weight, eps)
