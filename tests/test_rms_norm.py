import pytest
import torch
import torch.nn.functional as F

import fastcsmilu as fc
from fastcsmilu.ops import rms_norm

GPU = torch.cuda.is_available()
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
BACKENDS = [("cpu", "auto"), ("cpu", "reference")]
if GPU:
    BACKENDS += [("cuda", b) for b in ("auto", *fc.available_backends())]


@pytest.mark.parametrize("device,backend", BACKENDS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(1,), (0, 128), (2, 3, 127), (13, 4096), (4, 5120)])
def test_correctness(device, backend, dtype, shape):
    torch.manual_seed(123)
    x = torch.randn(shape, device=device, dtype=dtype)
    w = torch.randn(shape[-1], device=device, dtype=dtype)
    eps = 1e-5
    expected = F.rms_norm(x.float(), (shape[-1],), w.float(), eps).to(dtype)
    actual = rms_norm(x, w, eps, backend=backend)
    torch.testing.assert_close(actual, expected)
    assert actual.device == x.device and actual.dtype == dtype


@pytest.mark.parametrize("device,backend", BACKENDS)
def test_strided_input_and_zero_rows(device, backend):
    x = torch.randn(4, 1030, device=device)[:, ::2]
    x[0].zero_()
    w = torch.randn(1030, device=device)[::2]
    x0, w0 = x.clone(), w.clone()
    y = rms_norm(x, w, backend=backend)
    torch.testing.assert_close(y, F.rms_norm(x, (515,), w, 1e-6))
    torch.testing.assert_close(x, x0)
    torch.testing.assert_close(w, w0)
    assert y.data_ptr() != x.data_ptr()


@pytest.mark.parametrize("eps", [0, -1, float("inf"), float("nan")])
def test_eps(eps):
    with pytest.raises(ValueError, match="eps"):
        rms_norm(torch.ones(4), torch.ones(4), eps)


def test_input_contract():
    with pytest.raises(ValueError, match="hidden"):
        rms_norm(torch.empty(5, 0), torch.ones(0))
    with pytest.raises(ValueError, match="hidden"):
        rms_norm(torch.tensor(1.0), torch.ones(1))
    with pytest.raises(ValueError, match="weight"):
        rms_norm(torch.ones(4), torch.ones(1, 4))
    with pytest.raises(ValueError, match="weight"):
        rms_norm(torch.ones(4), torch.ones(3))
    with pytest.raises(TypeError, match="dtype"):
        rms_norm(torch.ones(4), torch.ones(4).half())
    with pytest.raises(TypeError, match="dtype"):
        rms_norm(torch.ones(4).double(), torch.ones(4).double())
    with pytest.raises(ValueError, match="device"):
        rms_norm(torch.ones(4), torch.ones(4, device="meta"))
    with pytest.raises(ValueError, match="backend"):
        rms_norm(torch.ones(4), torch.ones(4), backend="unknown")
    for backend in ("cuda", "triton"):
        with pytest.raises(RuntimeError, match="GPU"):
            rms_norm(torch.ones(4), torch.ones(4), backend=backend)


def test_auto_gradients():
    device = "cuda" if GPU else "cpu"
    x = torch.randn(3, 128, device=device, requires_grad=True)
    w = torch.ones(128, device=device, requires_grad=True)
    rms_norm(x, w).sum().backward()
    assert x.grad is not None and w.grad is not None
    for backend in ("cuda", "triton"):
        with pytest.raises(RuntimeError, match="GPU"):
            rms_norm(x, w, backend=backend)


@pytest.mark.skipif(not GPU, reason="GPU required")
def test_explicit_backend_limits():
    x = torch.ones((3, 16385), device="cuda")
    w = torch.ones(16385, device="cuda")
    with pytest.raises(RuntimeError, match="16384"):
        rms_norm(x, w, backend="triton")
    if not fc.has_native:
        with pytest.raises(RuntimeError, match="FASTCSMILU_BUILD"):
            rms_norm(x, w, backend="cuda")
    torch.testing.assert_close(rms_norm(x, w), rms_norm(x, w, backend="reference"))
