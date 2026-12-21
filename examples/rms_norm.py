"""Run after installing the wheel or an editable build."""

import torch

import fastcsmilu as fc

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
x = torch.randn(8, 4096, device=device, dtype=torch.float16)
weight = torch.randn(4096, device=device, dtype=x.dtype)
expected = fc.ops.rms_norm(x, weight, backend="reference")
print(f"device={device}, native target={fc.compiled_arch}")
for name in ("auto", *fc.available_backends()):
    y = fc.ops.rms_norm(x, weight, backend=name)
    torch.testing.assert_close(y, expected)
    print(f"{name:>10}  shape={tuple(y.shape)}  max_abs={(y - expected).abs().max().item():.3g}")
