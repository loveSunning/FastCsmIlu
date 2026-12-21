import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm(X, W, Y, width, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    offsets = row * width + cols
    mask = cols < width
    x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / width
    scale = tl.rsqrt(variance + eps)
    tl.store(Y + offsets, x * scale * weight, mask=mask)


def rms_norm(x, weight, eps):
    out = torch.empty_like(x)
    if not x.numel():
        return out
    width = x.shape[-1]
    block = triton.next_power_of_2(width)
    with torch.cuda.device(x.device):
        _rms_norm[(x.numel() // width,)](
            x, weight, out, width, eps, BLOCK=block,
            num_warps=4 if block <= 4096 else 8,
        )
    return out
