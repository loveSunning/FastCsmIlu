import pytest
import torch

import fastcsmilu as fc
from fastcsmilu.ops import rms_norm

NATIVE = fc.has_native and torch.cuda.is_available()
GPU_BACKENDS = [b for b in fc.available_backends() if b != "reference"]


@pytest.mark.skipif(not NATIVE, reason="Requires native GPU build")
def test_dispatcher_contract():
    op = torch.ops.fastcsmilu.rms_norm.default
    x = torch.randn(7, 251, device="cuda")
    w = torch.ones(251, device="cuda")
    torch.library.opcheck(op, (x, w, 1e-6))
    with pytest.raises(RuntimeError, match="contiguous"):
        op(x[:, ::2], w[::2], 1e-6)
    with pytest.raises(RuntimeError, match="dtype"):
        op(x, w.half(), 1e-6)


@pytest.mark.skipif(not NATIVE, reason="Requires native GPU build")
def test_dynamic_rows():
    compiled = torch.compile(rms_norm, dynamic=True, fullgraph=True, backend="eager")
    w = torch.randn(513, device="cuda")
    for rows in (4, 19):
        x = torch.randn(rows, 513, device="cuda")
        torch.testing.assert_close(compiled(x, w), rms_norm(x, w, backend="reference"))


@pytest.mark.parametrize("backend", GPU_BACKENDS)
def test_capture_and_replay(backend):
    x = torch.randn(11, 4096, device="cuda")
    w = torch.randn(4096, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            rms_norm(x, w, backend=backend)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        y = rms_norm(x, w, backend=backend)
    x.normal_()
    graph.replay()
    torch.testing.assert_close(y, rms_norm(x, w, backend="reference"))
