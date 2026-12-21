"""Platform-specific RMSNorm runs with a shared timing and reporting protocol."""

import argparse
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import statistics
import sys


ARCHES = {"cuda": ("cuda",), "corex": ("ivcore11", "ivcore30")}
REPORTS = Path(__file__).resolve().parent / "reports"


def parse_args(platform, argv):
    parser = argparse.ArgumentParser(description=f"FastCsmIlu RMSNorm on {platform}")
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 16, 256, 1024])
    parser.add_argument("--hidden", type=int, nargs="+", default=[4096])
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--backend", nargs="+", choices=("cuda", "reference", "triton"),
                        default=["cuda"], help="cuda selects the native kernel on both platforms")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--profile-only", action="store_true",
                        help="one native shape for external profilers, no timing or Markdown")
    parser.add_argument("--dry-run", action="store_true", help="show the plan without importing torch")
    args = parser.parse_args(argv)
    if min(*args.rows, *args.hidden, args.warmup, args.iters, args.repeats) <= 0:
        parser.error("rows, hidden, warmup, iters and repeats must be positive")
    if "triton" in args.backend and max(args.hidden) > 16384:
        parser.error("the Triton backend requires hidden <= 16384")
    if args.profile_only and (len(args.rows) != 1 or len(args.hidden) != 1 or args.backend != ["cuda"]):
        parser.error("--profile-only requires one rows value, one hidden value and --backend cuda")
    return args


def warm_up(torch, op, x, weight, ref, backend, args):
    torch.testing.assert_close(op(x, weight, backend=backend), ref)
    for _ in range(args.warmup):
        op(x, weight, backend=backend)
    torch.cuda.synchronize()


def measure(torch, op, x, weight, backend, args):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(args.repeats):
        start.record()
        for _ in range(args.iters):
            op(x, weight, backend=backend)
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000 / args.iters)
    us = statistics.median(samples)
    if us <= 0:
        raise RuntimeError("GPU event time is zero. Increase --iters.")
    byte_count = (2 * x.numel() + weight.numel()) * x.element_size()
    return us, byte_count / us / 1000


def main(platform):
    args = parse_args(platform, sys.argv[1:])
    directory = REPORTS / platform
    print(f"RMSNorm {platform} | rows={args.rows} hidden={args.hidden} dtype={args.dtype}")
    print(f"backends={args.backend} warmup={args.warmup} iters={args.iters}")
    if not args.profile_only:
        print(f"repeats={args.repeats} reports={directory}")
    if args.dry_run:
        return

    import torch
    import fastcsmilu as fc

    if fc.compiled_arch not in ARCHES[platform]:
        raise SystemExit(f"Expected {ARCHES[platform]}, got {fc.compiled_arch!r} from {fc.__file__}")
    if not torch.cuda.is_available():
        raise SystemExit("A GPU accessible through torch.cuda is required.")
    missing = set(args.backend) - set(fc.available_backends())
    if missing:
        raise SystemExit(f"Unavailable backends: {sorted(missing)}")

    now = datetime.now(timezone.utc)
    command = " ".join(["python", f"performance/{platform}/rms_norm.py", *sys.argv[1:]])
    lines = [
        f"# RMSNorm · {platform.upper()}",
        "",
        f"- UTC: {now.isoformat()}",
        f"- GPU: {torch.cuda.get_device_name()} (device {torch.cuda.current_device()})",
        f"- Python: {sys.version.split()[0]} · PyTorch: {torch.__version__}",
        f"- FastCsmIlu: `{fc.__file__}` · compiled_arch: `{fc.compiled_arch}`",
        f"- dtype: {args.dtype} · eps: 1e-6 · seed: 42",
        f"- Warmup: {args.warmup} · iterations per sample: {args.iters} · samples: {args.repeats}",
        f"- Command: `{command}`",
        "",
        "| Rows | Hidden | Backend | Median (µs) | Effective GB/s | Correctness |",
        "| ---: | ---: | :--- | ---: | ---: | :--- |",
    ]
    if not args.profile_only:
        print(*lines[-2:], sep="\n")
    torch.manual_seed(42)
    op = fc.ops.rms_norm
    with torch.inference_mode():
        for rows, hidden in product(args.rows, args.hidden):
            x = torch.randn((rows, hidden), device="cuda", dtype=getattr(torch, args.dtype))
            weight = torch.randn(hidden, device="cuda", dtype=x.dtype)
            ref = op(x, weight, backend="reference")
            for backend in args.backend:
                warm_up(torch, op, x, weight, ref, backend, args)
                if args.profile_only:
                    for _ in range(args.iters):
                        op(x, weight, backend=backend)
                    torch.cuda.synchronize()
                    return
                us, gbps = measure(torch, op, x, weight, backend, args)
                line = f"| {rows} | {hidden} | {backend} | {us:.3f} | {gbps:.2f} | PASS |"
                print(line, flush=True)
                lines.append(line)

    directory.mkdir(parents=True, exist_ok=True)
    report = directory / f"rms_norm_{args.dtype}_{now:%Y%m%dT%H%M%S_%fZ}.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {report}")
