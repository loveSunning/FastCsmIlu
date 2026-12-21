"""GPU event timing with a correctness check and untimed warmup."""

import argparse
import statistics

import torch

import fastcsmilu as fc


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--backend", choices=["all", "cuda", "triton", "reference"], default="all")
    args = parser.parse_args()
    if min(args.rows, args.hidden, args.iters) <= 0:
        parser.error("rows, hidden and iters must be positive")
    if not torch.cuda.is_available():
        parser.error("GPU required")
    torch.manual_seed(42)
    x = torch.randn((args.rows, args.hidden), device="cuda", dtype=getattr(torch, args.dtype))
    w = torch.randn(args.hidden, device="cuda", dtype=x.dtype)
    ref = fc.ops.rms_norm(x, w, backend="reference")
    candidates = fc.available_backends() if args.backend == "all" else (args.backend,)
    print(torch.cuda.get_device_name(), tuple(x.shape), args.dtype)
    print("backend       median_us    effective_GB/s")
    for name in candidates:
        if name == "triton" and args.hidden > 16384 and args.backend == "all":
            print("triton        skipped (hidden > 16384)")
            continue
        torch.testing.assert_close(fc.ops.rms_norm(x, w, backend=name), ref)
        for _ in range(10):
            fc.ops.rms_norm(x, w, backend=name)
        torch.cuda.synchronize()
        times = []
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(7):
            start.record()
            for _ in range(args.iters):
                fc.ops.rms_norm(x, w, backend=name)
            stop.record()
            stop.synchronize()
            times.append(start.elapsed_time(stop) * 1000 / args.iters)
        us = statistics.median(times)
        byte_count = (2 * x.numel() + w.numel()) * x.element_size()
        print(f"{name:<12} {us:10.2f} {byte_count / us / 1000:16.2f}")


if __name__ == "__main__":
    main()
