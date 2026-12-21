"""Build and run isolated profiling or binary inspection commands for RMSNorm."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from _rms_norm import ARCHES, REPORTS


TOOLS = {
    "cuda": ("ncu", "nsys", "cuobjdump", "nvdisasm"),
    "corex": ("ixkn-cli", "ixsys", "ixobjdump"),
}
STATIC = {"cuobjdump", "nvdisasm", "ixobjdump"}
WARMUP = 10


def parse_args(platform, argv):
    parser = argparse.ArgumentParser(description=f"RMSNorm diagnostics on {platform}")
    tools = parser.add_subparsers(dest="tool", required=True)
    for name in TOOLS[platform]:
        tool = tools.add_parser(name)
        tool.add_argument("--dry-run", action="store_true", help="preview only, no files or GPU")
        if name in STATIC:
            tool.add_argument("--binary", type=Path, help="inspect a specific _C.so or _C.pyd")
        else:
            tool.add_argument("--rows", type=int, default=256)
            tool.add_argument("--hidden", type=int, default=4096)
            tool.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    args = parser.parse_args(argv)
    if args.tool not in STATIC and min(args.rows, args.hidden) <= 0:
        parser.error("rows and hidden must be positive")
    if args.tool in STATIC and args.binary and args.binary.suffix.lower() not in (".so", ".pyd"):
        parser.error("--binary expects a .so or .pyd extension")
    return args


def profile_command(platform, args):
    # warm_up() launches the native kernel once for correctness, then WARMUP times.
    sample = ["--launch-skip", str(1 + WARMUP), "--launch-count", "1"]
    options = {
        "ncu": ["--set", "full", "--kernel-name", "regex:rms_norm", *sample, "-o", "kernel"],
        "ixkn-cli": ["--set", "default", "-k", ".*rms_norm.*", *sample, "-o", "kernel"],
        "nsys": ["profile", "--trace=cuda", "--sample=none", "-o", "timeline"],
        "ixsys": ["-o", "timeline", "--trace", "cuda", "--print-gpu-summary"],
    }
    target = Path(__file__).resolve().parent / platform / "rms_norm.py"
    iterations = "1" if args.tool in ("ncu", "ixkn-cli") else "20"
    return [
        args.tool, *options[args.tool], sys.executable, str(target), "--profile-only",
        "--rows", str(args.rows), "--hidden", str(args.hidden), "--dtype", args.dtype,
        "--backend", "cuda", "--warmup", str(WARMUP), "--iters", iterations,
    ]


def binary_commands(tool, filename):
    if tool == "cuobjdump":
        return [
            ("images.txt", [tool, "--list-elf", filename]),
            ("resources.txt", [tool, "--dump-resource-usage", filename]),
            ("sass.txt", [tool, "--dump-sass", filename]),
        ]
    if tool == "nvdisasm":
        return [("extract.txt", ["cuobjdump", "--extract-elf", "all", filename])]
    return [
        ("images.txt", [tool, "--lelf", filename]),
        ("functions.txt", [tool, "--ltext", filename]),
        ("sass.txt", [tool, "--sass", filename]),
        ("extract.txt", [tool, "--xelf", "all", filename]),
    ]


def extension_path(platform, supplied):
    if supplied:
        return supplied.resolve(strict=True)
    import fastcsmilu as fc

    if fc.compiled_arch not in ARCHES[platform]:
        raise SystemExit(f"Expected {ARCHES[platform]}, got {fc.compiled_arch!r} from {fc.__file__}")
    from fastcsmilu import _C

    return Path(_C.__file__).resolve(strict=True)


def executable(name):
    path = shutil.which(name)
    if not path:
        raise SystemExit(f"Missing diagnostic tool on PATH: {name}")
    # Windows Nsight Compute often exposes only a batch launcher on PATH.
    if name == "ncu" and path.lower().endswith(".bat"):
        native = Path(path).parent / "target/windows-desktop-win7-x64/ncu.exe"
        if native.is_file():
            return str(native)
    return path


def display(command):
    return subprocess.list2cmdline(command) if sys.platform == "win32" else shlex.join(command)


def main(platform):
    args = parse_args(platform, sys.argv[1:])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = REPORTS / platform / args.tool / stamp
    print(f"Output: {directory}")
    binary = None
    if args.tool in STATIC:
        if not args.dry_run:
            binary = extension_path(platform, args.binary)
        print(f"Input: {binary or args.binary or 'installed fastcsmilu._C'}")
        source = binary or args.binary
        filename = "_C" + source.suffix if source else "<extension>"
        commands = binary_commands(args.tool, filename)
    else:
        commands = [("profile.log", profile_command(platform, args))]

    if args.dry_run:
        for log, command in commands:
            print(f"{display(command)} -> {log}")
        if args.tool == "nvdisasm":
            print("nvdisasm <each extracted .cubin> -> <filename>.sass.txt")
        return

    required = {cmd[0] for _, cmd in commands} | {args.tool}
    tools = {name: executable(name) for name in required}
    directory.mkdir(parents=True, exist_ok=False)
    manifest = directory / "commands.txt"
    manifest.write_text(f"Input: {binary}\n" if binary else "", encoding="utf-8")

    def run(log, command):
        cmd = [tools[command[0]], *command[1:]]
        with manifest.open("a", encoding="utf-8") as record:
            print(display(cmd), file=record)
        with (directory / log).open("wb") as output:
            result = subprocess.run(cmd, cwd=directory, stdout=output, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"{command[0]} failed ({result.returncode}). See {directory / log}")

    if binary:
        # Some extractors write beside their input. Keep the installed package untouched.
        staged = directory / filename
        shutil.copyfile(binary, staged)
        try:
            for log, command in commands:
                run(log, command)
        finally:
            staged.unlink()
        if args.tool == "nvdisasm":
            images = sorted(directory.glob("*.cubin"))
            if not images:
                raise SystemExit(f"No cubin extracted. See {directory / 'extract.txt'}")
            for image in images:
                run(image.name + ".sass.txt", ["nvdisasm", image.name])
    else:
        run(*commands[0])
        expected = {"nsys": "*.nsys-rep", "ncu": "*.ncu-rep", "ixkn-cli": "*.ixkn-rep",
                    "ixsys": "timeline*"}[args.tool]
        if not any(p.is_file() and p.stat().st_size for p in directory.glob(expected)):
            raise SystemExit(f"Missing {expected}. Check {directory / 'profile.log'}")
    print(f"Finished. Inspect {directory}")
